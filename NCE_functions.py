def get_CE_loss(cos_sim, batch_yy, loss_fn):

    nnz_rows, nnz_cols = torch.nonzero(batch_yy, as_tuple=True)
    reps = torch.sum(batch_yy, dim=1, dtype=torch.int32)

    logits = torch.where(batch_yy == 1, -torch.inf, cos_sim)
    logits = torch.repeat_interleave(logits, reps, dim=0)
    logits[np.arange(len(nnz_cols)), nnz_cols] = cos_sim[nnz_rows, nnz_cols]

    amb_logits = logits - cos_sim[nnz_rows, nnz_cols][..., None]
    sorted_logits, _ = torch.sort(amb_logits, descending = True)
    rank = torch.argwhere(sorted_logits == 0)
    rank = rank[:, 1].type(torch.FloatTensor)

    logits = F.softmax(logits, dim=1)

    target = torch.ones_like(logits).to(logits.device) * 0.05/cos_sim.shape[1]
    target[np.arange(len(nnz_cols)), nnz_cols] = 0.95

    mask = torch.repeat_interleave(batch_yy, reps, dim=0)
    mask = torch.where(mask == 1, 0, 1)
    mask[np.arange(len(nnz_cols)), nnz_cols] = 1.

    loss = loss_fn(logits, target)
    loss *= mask

    return loss.mean(), rank.mean().to(loss.device)

for epoch in range(init_ep, args.epochs+1):
    start_time = time.time()
    total_loss = 0.
    KRANK, QRANK = 0., 0.
    snet.train()
    torch.set_grad_enabled(True)
    accelerator.print(f"Started epoch {epoch} at {time.ctime(start_time)}")
    pbar = tqdm(train_loader, disable=not accelerator.is_main_process)
    
    for data in pbar: #train_loader:
        optimizer.zero_grad()
        batch_size = data['batch_size']
        batch_yy = data["selection"]
        doc_embs, label_embs = snet(data['doc_ii'], data['doc_am'], data['lbl_ii'], data['lbl_am'])

        cos_sim = label_embs @ doc_embs.T
        
        loss_kwd, kwd_rank = get_CE_loss(cos_sim, batch_yy, loss_fn)
        loss_qry, qry_rank = get_CE_loss(cos_sim.T, batch_yy.T, loss_fn)

        KRANK += kwd_rank
        QRANK += qry_rank

        loss = loss_kwd + loss_qry
        
        pbar.set_description(f"Epoch: {epoch}, LL: {loss_kwd.item():.6f}, QL: {loss_qry.item():.6f}, Kwd_Rank = {kwd_rank.item():.2f}, Qry_Rank = {qry_rank.item():.2f}")
        
        accelerator.backward(loss)
        optimizer.step()
        scheduler.step()    
        total_loss += loss.detach()
