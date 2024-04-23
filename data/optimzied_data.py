    





    









    def collate_fn(self, batch):
        batch_docs = np.array([x['doc_idx'] for x in batch])

        doc_ii = self.docs['input_ids'][batch_docs]
        doc_am = self.docs['attention_mask'][batch_docs]

        pos_pool = np.unique(np.array([y for x in batch for y in x['batch_pos_lbls']]).flatten())
        
        neg_pool = np.array([y for x in batch for y in x['query_neg_pool']]).flatten()
        neg_pool_mask = ~np.isin(neg_pool, pos_pool)
        neg_pool = neg_pool[neg_pool_mask]
        
        neg_pool, counts = np.unique(neg_pool, return_counts=True)
        neg_pool_size = self.max_batch_size - len(pos_pool)

        if neg_pool_size < len(neg_pool):
            counts = np.power(counts, 0.5)
            neg_prob_dist = counts/sum(counts)
            neg_pool = np.random.choice(neg_pool, size = neg_pool_size, replace = False, p = neg_prob_dist)

        batch_labels = np.union1d(pos_pool, neg_pool)

        lbl_ii = self.lbls['input_ids'][batch_labels]
        lbl_am = self.lbls['attention_mask'][batch_labels]

        target_cnst = np.zeros((len(batch_docs), len(batch_labels)), dtype=np.float32)

        collated = {'target': {'lbls': []}}
        for i, b in enumerate(batch):
            collated['target']['lbls'].append(torch.tensor(b['pos_lbls']))
            target_cnst[i] = np.isin(batch_labels, b['pos_lbls']).astype(np.float32)

        collated['target']['target_cnst'] = torch.from_numpy(target_cnst)
        collated['target']['cnst_labels'] = torch.from_numpy(batch_labels)

        max_doc, max_lbl = torch.max(torch.sum(doc_am, dim=1)), torch.max(torch.sum(lbl_am, dim=1))

        collated['docs'] = {'input_ids': doc_ii[:, :max_doc], 'attention_mask': doc_am[:, :max_doc]}
        collated['lbls'] = {'input_ids': lbl_ii[:, :max_lbl], 'attention_mask': lbl_am[:, :max_lbl]}

        return collated