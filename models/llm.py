import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import torch
from tqdm import tqdm
from transformers import BitsAndBytesConfig
from models.anns import FaissMIPSIndex
import torch.nn.functional as F
import torch.distributed as dist

def print_trainable_parameters(model):
	trainable_params = 0
	all_param = 0
	for _, param in model.named_parameters():
		all_param += param.numel()
		if param.requires_grad:
			trainable_params += param.numel()
	print(
		f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param:.2f}"
	)


class LLM(nn.Module):
	def __init__(self, params):
		super(LLM, self).__init__()
		bnb_config = BitsAndBytesConfig(load_in_4bit=True,
								bnb_4bit_quant_type='nf4',
								bnb_4bit_compute_dtype=torch.bfloat16,
								bnb_4bit_use_double_quant=True)
		
		model = AutoModelForCausalLM.from_pretrained('microsoft/Phi-3-mini-4k-instruct', 
											   trust_remote_code=True, torch_dtype="auto", 
											   quantization_config=bnb_config, #device_map='auto', 
											   attn_implementation="flash_attention_2")
		print('Loaded with optimizations')
		self.tokenizer = AutoTokenizer.from_pretrained('microsoft/Phi-3-mini-4k-instruct')
		self.tokenizer.pad_token = self.tokenizer.eos_token
		config = LoraConfig(
			r=24,
			lora_alpha=36,
			lora_dropout=0.1,
			bias="none",
			target_modules=['qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj'],
			task_type="SEQ_CLS",
		)
		self.model = get_peft_model(model, config)
		print_trainable_parameters(self.model)
		self.embed_dim = self.model.config.hidden_size
		self.dataset = params.dataset
		self.num_proc = params.num_proc
		self.device = params.device
		self.num_labels = params.num_labels
		self.shortlist_size = params.shortlist_size
		self.anns = FaissMIPSIndex(torch.cuda.current_device())
		self.add_dual_loss = params.add_dual_loss
		self.loss_crit = params.DE_loss

		self.contrastive_dims = params.contrastive_dims
		self.temp = nn.Parameter(torch.tensor(params.temp)) 
		self.proc_id = int(str(params.device)[-1])
		print(f"Using temp = {self.temp.item()} for this model training.")
		self.init_classifiers()
		self.loss_fn = nn.BCEWithLogitsLoss()
		lr = params.lr
		# wd = 0.05
		
		self.dense_grouped_params = [
			{'params': [*self.model.parameters()], 'lr': lr},
			{'params': [*self.cnst_head[0].parameters()], 'lr': lr*10},
		]

	def state_dict(self):
		state = self.model.state_dict()
		for name in list(state.keys()):
			if "lora" not in name:
				state.pop(name)
		return state
	
	def init_classifiers(self):
		self.cnst_head = nn.Sequential(nn.Linear(self.embed_dim, self.contrastive_dims).bfloat16(), nn.Tanh(), nn.Dropout(0.1))
		nn.init.xavier_uniform_(self.cnst_head[0].weight)
		nn.init.zeros_(self.cnst_head[0].bias)
	
	def load_state_dict(self, state_dict, strict = False):
		self.model.load_state_dict(state_dict, strict = strict)
	
	def get_dataset_embeddings(self, dataloader, is_doc=False, tqdm_disable=False):
		cnst_embeddings = torch.zeros((len(dataloader.dataset), self.contrastive_dims)).float().cuda()
		self.eval()
		with torch.no_grad():
			for batch in tqdm(dataloader, disable=tqdm_disable):
				x = {k: v.cuda() for k, v in batch['docs'].items()}
				cnst_emb = self.encode(x)
				cnst_embeddings[batch["indices"]] = cnst_emb.detach().float()
		self.train()

		if self.num_proc > 1:
			dist.all_reduce(cnst_embeddings, op=dist.ReduceOp.SUM)

		if is_doc:
			return cnst_embeddings, None    
		return cnst_embeddings 
	
	def compute_loss(self, sim, target, loss_crit):
		num_pos = target.sum(-1)
		
		if loss_crit == 'balanced-supcon':            
			target_mask_pos = target/num_pos[..., None]
			denom_mask = torch.where(target_mask_pos == 0., 1., target_mask_pos)
			
			denom_val = (torch.exp(sim) * denom_mask).sum(-1)            
			log_probs = sim - torch.log(denom_val)[..., None]

			soft_logits = (target * log_probs).sum(dim=-1) 
			loss = - (soft_logits/num_pos).mean()

		elif loss_crit == 'decoupled-supcon':
			pos_rows, pos_cols = torch.nonzero(target, as_tuple=True)
			sim_pos = sim[pos_rows, pos_cols]
			sim[pos_rows, pos_cols] = -100.0

			log_denom = sim.logsumexp(1)
			log_denom = torch.logaddexp(log_denom[pos_rows], sim_pos)

			log_prob = sim_pos - log_denom
			loss = -(log_prob / num_pos[pos_rows]).sum() / sim.shape[0]

		elif loss_crit == 'supcon':
			exp_sim = F.log_softmax(sim, dim=-1) 
			soft_logits = (target * exp_sim).sum(dim=-1)             
			loss = - (soft_logits/num_pos).mean()
		
		else:
			raise ValueError(f"{loss_crit} loss not implemented")
		
		return loss

	def encode(self, x, is_doc=False):
		input_ids, attn_mask = x['input_ids'], x['attention_mask']

		max_len = torch.max(torch.sum(attn_mask, dim=1))
		input_ids, attn_mask = input_ids[:, -max_len:], attn_mask[:, -max_len:]
		bert_out = self.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
		cnst_emb = F.normalize(self.cnst_head(bert_out.hidden_states[-1][:, -1])) # Choosing embedding of last_token, since there is causual masking -> NOTE: remove??
		return cnst_emb
	
	def forward(self, docs, lbls = None, target = None, 
				doc_batch_size = None, lbl_batch_size = None, step=100):

		target = target['target_cnst']#, target['num_pos_labs']
		pos_lbl_idx = target.sum(0).nonzero().squeeze()
		doc_embs = self.encode(docs)
		lbl_embs = self.encode(lbls)

		if self.num_proc > 1:            
			global_doc_embs = torch.zeros(target.shape[0], doc_embs.shape[1]).to(self.device)
			global_doc_embs[doc_batch_size*self.proc_id : doc_batch_size*(self.proc_id + 1)] = doc_embs
			dist.all_reduce(global_doc_embs, op=dist.ReduceOp.SUM)
			doc_embs = global_doc_embs

			global_lbl_embs = torch.zeros(target.shape[1], lbl_embs.shape[1]).to(self.device)
			global_lbl_embs[lbl_batch_size*self.proc_id : lbl_batch_size*(self.proc_id + 1)] = lbl_embs
			dist.all_reduce(global_lbl_embs, op=dist.ReduceOp.SUM)
			lbl_embs = global_lbl_embs

		cos_sim = (doc_embs @ lbl_embs.T)*self.temp
		loss_doc = self.compute_loss(cos_sim, target, self.loss_crit)
		
		if self.add_dual_loss:
			loss_lbl = self.compute_loss(cos_sim.T[pos_lbl_idx], target.T[pos_lbl_idx], self.loss_crit)
		else:
			loss_lbl = torch.tensor(0.).to(self.device)
		
		return loss_doc, cos_sim.sigmoid(), loss_lbl, None, None
