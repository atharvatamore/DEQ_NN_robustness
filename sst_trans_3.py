import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
from tqdm import tqdm
import os
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
import torch.autograd as autograd
import json

TRAIN_GAUSSIAN=[False,0]
TEST_GAUSSIAN=[False,0]
JACOBIAN=False
JACOBIAN_REG=0
PGD_TRAIN=False
PGD_TEST=False

SERIALIZED_SMOOTHING = False
SERIALIZED_NOISE_STD = 0
WORD_DROP_TRAIN=[False,0]
WORD_DROP_TEST=[False,0]


device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
#done
def anderson(f, x0, m=5, lam=1e-4, max_iter=50, tol=1e-2, beta = 1.0):
    """ Anderson acceleration for fixed point iteration. """
    bsz, seq_l, d = x0.shape
    X = torch.zeros(bsz, m, seq_l*d, dtype=x0.dtype, device=x0.device)
    F = torch.zeros(bsz, m, seq_l*d, dtype=x0.dtype, device=x0.device)
    X[:,0], F[:,0] = x0.view(bsz, -1), f(x0).view(bsz, -1)
    X[:,1], F[:,1] = F[:,0], f(F[:,0].view_as(x0)).view(bsz, -1)
    
    H = torch.zeros(bsz, m+1, m+1, dtype=x0.dtype, device=x0.device)
    H[:,0,1:] = H[:,1:,0] = 1
    y = torch.zeros(bsz, m+1, 1, dtype=x0.dtype, device=x0.device)
    y[:,0] = 1
    
    res = []
    for k in range(2, max_iter):
        n = min(k, m)
        G = F[:,:n]-X[:,:n]
        H[:,1:n+1,1:n+1] = torch.bmm(G,G.transpose(1,2)) + lam*torch.eye(n, dtype=x0.dtype,device=x0.device)[None]
        alpha = torch.linalg.solve(H[:,:n+1,:n+1],y[:,:n+1])[:, 1:n+1, 0] #changes
        
        X[:,k%m] = beta * (alpha[:,None] @ F[:,:n])[:,0] + (1-beta)*(alpha[:,None] @ X[:,:n])[:,0]
        F[:,k%m] = f(X[:,k%m].view_as(x0)).view(bsz, -1)
        res.append((F[:,k%m] - X[:,k%m]).norm().item()/(1e-5 + F[:,k%m].norm().item()))
        if (res[-1] < tol):
            break
    return X[:,k%m].view_as(x0), res

def forward_iteration(f, x0, max_iter=50, tol=1e-2):
    f0 = f(x0)
    res = []
    for k in range(max_iter):
        x = f0
        f0 = f(x)
        res.append((f0 - x).norm().item() / (1e-5 + f0.norm().item()))
        if (res[-1] < tol):
            break
    return f0, res

class DEQFixedPoint(nn.Module):
    def __init__(self, f, solver, **kwargs):
        super().__init__()
        self.f = f
        self.solver = solver
        self.kwargs = kwargs
        
    def forward(self, x,mask=None):
        # compute forward pass and re-engage autograd tape
        with torch.no_grad():
            z, self.forward_res = self.solver(lambda z : self.f(z, x,mask), torch.zeros_like(x), **self.kwargs)#changes
        z = self.f(z,x,mask)
        
        # set up Jacobian vector product (without additional forward calls)
        z0 = z.clone().detach().requires_grad_()
        f0 = self.f(z0,x,mask)
        def backward_hook(grad):
            grad_input=grad.clone().detach()
            g, self.backward_res = self.solver(lambda y : autograd.grad(f0, z0, y, retain_graph=True)[0] + grad_input,
                                               grad_input, **self.kwargs)
            return g
                
        z.register_hook(backward_hook)
        return z

class Transformer_layer(nn.Module):
    #ref-https://www.datacamp.com/tutorial/building-a-transformer-with-py-torch
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads,dropout=dropout,batch_first=True)
        self.lin1=nn.Linear(d_model,d_ff)
        self.lin2=nn.Linear(d_ff,d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)#changes
        self.dropout = nn.Dropout(dropout)
        
        #changes
        nn.init.normal_(self.lin1.weight,0,0.01)
        nn.init.normal_(self.lin2.weight,0,0.01)
    def forward(self,z,x,mask=None):
        attn_output,_ = self.self_attn(z, z, z, key_padding_mask=mask)
        z = self.norm1(z + self.dropout(attn_output))
        
        ff_output = self.lin2(self.dropout(F.relu(self.lin1(z))))
        ff_output = self.dropout(ff_output)
        #changes
        return self.norm3(z+ff_output+self.norm2(x))

class DEQTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_heads=4, d_ff=512, max_seq_length=128, dropout=0.1,num_classes=2,solver='anderson',tol=1e-2,max_iter=20,tokenizer=None):
        super().__init__()
        self.tokenizer=tokenizer
        self.encoder_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = nn.Embedding(max_seq_length,d_model)
        self.dropout = nn.Dropout(dropout)
        self.deq_layer=Transformer_layer(d_model,num_heads,d_ff,dropout)
        solver=anderson
        self.deq=DEQFixedPoint(lambda z,x,mask:self.deq_layer(z,x,mask), solver, tol=tol, max_iter=max_iter)
        self.endLayer=nn.Linear(d_model,num_classes)
        
        

    def forward(self, input, attention_mask=None,y=None,precomputed_emb=None):
        if precomputed_emb is not None:
            x=precomputed_emb
            bsz, seq_len,_=x.shape
        else:
            bsz, seq_len=input.shape
            
            if self.training and WORD_DROP_TRAIN[0]:
                input=token_dropout(input,WORD_DROP_TRAIN[1],self.tokenizer)
            elif not self.training and WORD_DROP_TEST[0]:
                input=token_dropout(input,WORD_DROP_TEST[1],self.tokenizer)
            embedding=self.encoder_embedding(input)
            pos_ids = torch.arange(seq_len, device=input.device).unsqueeze(0).expand(bsz, -1)
            pos_enc=self.positional_encoding(pos_ids)
            x=self.dropout(embedding+pos_enc)
            if PGD_TRAIN and self.training:
                x=pgd(x,attention_mask,y,self,0.05,3,0.01)
            if PGD_TEST and not self.training:
                x=pgd(x,attention_mask,y,self,0.1,5,0.01)
            if TRAIN_GAUSSIAN[0] and self.training:
                x=x + np.sqrt(TRAIN_GAUSSIAN[1])*torch.randn_like(x)
            elif not self.training and TEST_GAUSSIAN[0]:
                x=x + np.sqrt(TEST_GAUSSIAN[1])*torch.randn_like(x)
        
        if attention_mask is not None:
            mask = (attention_mask == 0)
        else:
            mask = None
        
        z=self.deq(x,mask)
        
        #reference claude
        if mask is not None:
            # Mean pooling over non-masked tokens
            mask_expanded = (~mask).unsqueeze(-1).float()
            pooled = (z * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1)
        else:
            pooled = z.mean(dim=1)
        


        output = self.endLayer(pooled)
        return output
#taken help from claude
def token_dropout(input,prob,tokenizer):
    mask=torch.rand(input.shape,device=device)<prob
    pad_id = tokenizer.pad_token_id
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    mask = mask & (input != pad_id) & (input != cls_id) & (input != sep_id)
    # mask=mask & (input>4)
    input=input.clone()
    input[mask]=tokenizer.unk_token_id
    return input
# def pgd(embeddings,attention_mask,y,model,error,max_iter,a):
#     pgd_noise=torch.zeros_like(embeddings).uniform_(-error,error).to(device)
#     pgd_noise.requires_grad_()
#     # if attention_mask is not None:
#     #     mask = (attention_mask == 0)
#     # else:
#     #     mask = None
    
#     for i in range(max_iter):
#         output=model(input=None,precomputed_emb=embeddings+pgd_noise,attention_mask=attention_mask)
#         # if mask is not None:
#         #     # Mean pooling over non-masked tokens
#         #     mask_expanded = (~mask).unsqueeze(-1).float()
#         #     pooled = (output * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1)
#         # else:
#         #     pooled = output.mean(dim=1)
#         # output = model.endLayer(pooled)
#         loss = nn.CrossEntropyLoss()(output, y)
#         grad=torch.autograd.grad(loss,pgd_noise)[0]
#         # gradient=pgd_noise.grad.detach()
#         with torch.no_grad():
#             pgd_noise=pgd_noise+a*grad.sign()
#             pgd_noise=torch.clamp(pgd_noise,-error,error)
#         pgd_noise.requires_grad_()
#     return (embeddings+pgd_noise).detach()
def pgd(embeddings, attention_mask, y, model, epsilon, max_iter, alpha):
    pgd_noise = torch.zeros_like(embeddings).uniform_(-epsilon, epsilon).to(device)
    pgd_noise.requires_grad_(True)

    for _ in range(max_iter):
        # Forward pass with gradient on (only this block needs grad)
        output = model(input=None, precomputed_emb=embeddings + pgd_noise,
                       attention_mask=attention_mask)
        
        loss = F.cross_entropy(output, y)
        grad = torch.autograd.grad(loss, pgd_noise)[0]

        # PGD update WITHOUT tracking gradients
        with torch.no_grad():
            pgd_noise += alpha * grad.sign()
            pgd_noise.clamp_(-epsilon, epsilon)

        pgd_noise.requires_grad_(True)

    # Final combined tensor detached
    return (embeddings + pgd_noise).detach()

def prep_data(train_gaus=[False,0],test_gaus=[False,0]):
    data=load_dataset("glue","sst2")
    tokenizer=AutoTokenizer.from_pretrained('bert-base-uncased')
    #claude
    def tokenize(batch):
        return tokenizer(
            batch['sentence'],
            padding='max_length',
            truncation=True,
            max_length=128
        )
    
    


    train_data=data['train'].map(tokenize,batched=True)
    test_data=data['test'].map(tokenize,batched=True)
    val_data=data['validation'].map(tokenize,batched=True)
    
    train_data.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    test_data.set_format(type='torch', columns=['input_ids', 'attention_mask'])
    val_data.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    train_load=DataLoader(train_data,64,True)
    test_load=DataLoader(test_data,64,False)
    val_load=DataLoader(val_data,64,False)
    return train_load, val_load,test_load,tokenizer

def epoch2(loader, model, opt=None):
    total_loss, total_err=0,0
    model.eval() if opt is None else model.train()
    for batch in tqdm(loader, leave=False):
        input,attention_mask,y = batch["input_ids"].to(device), batch['attention_mask'].to(device),batch['label'].to(device)
        # if PGD_TRAIN and opt is not None:
        #     X=pgd(X,y,model,0.1,10,0.01)
        # if PGD_TEST and opt is None:
        #     X=pgd(X,y,model,0.1,10,0.01) 
        if JACOBIAN and opt is not None:
            bsz, seq_len=input.shape
            embedding=model.encoder_embedding(input)
            pos_ids = torch.arange(seq_len, device=input.device).unsqueeze(0).expand(bsz, -1)
            pos_enc=model.positional_encoding(pos_ids)
            x=model.dropout(embedding+pos_enc)
            x.requires_grad_(True)
            pred_y = model(input=None,attention_mask=attention_mask,y=y,precomputed_emb=x)
        else:
            pred_y = model(input,attention_mask,y)
        loss = nn.CrossEntropyLoss()(pred_y, y)
        # Jacobian regularization on logits wrt input
        
        # loss = loss_clean
        if JACOBIAN and opt is not None:
            rand_v=torch.randn_like(pred_y)
            rand_v=rand_v/torch.norm(rand_v,dim=1,keepdim=True)
            
            jacobian_approx=torch.autograd.grad(
                inputs=x,
                outputs=pred_y,
                grad_outputs=rand_v,
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            
            loss=loss+ JACOBIAN_REG * ((jacobian_approx**2).sum())/x.shape[0]
        # yp = logits_clean.detach()  # for accuracy
        
        if opt:
            opt.zero_grad()
            loss.backward()
            if sum(torch.sum(torch.isnan(p.grad)) for p in model.parameters() if p.grad is not None) == 0:
                opt.step()
        
        total_err += (pred_y.max(dim=1)[1] != y).sum().item()
        total_loss += loss.item() * input.shape[0]
        
    
    error_rate = total_err / len(loader.dataset)
    accuracy = (1 - error_rate) * 100
    avg_loss = total_loss / len(loader.dataset)
    
    
    return accuracy, avg_loss

def driver(file_name="normal"):
    # train_gaussian=[fal,1]
    # test_gaussian=[True,1]
    os.makedirs(f"plots_sst/{file_name}",exist_ok=True)
    train_load,val_load,test_load,tokenizer=prep_data()
    all_trainacc_history=[]
    all_trainloss_history=[]
    all_normal_acc=[]
    all_normal_loss=[]
    all_gaus_acc=[]
    all_gaus_loss=[]
    all_pgd_acc=[]
    all_pgd_loss=[]
    all_drop_acc=[]
    all_drop_loss=[]
    best_val_acc=None
    best_val_gaus=None
    best_val_pgd=None
    best_val_drop=None
    
    model=DEQTransformer(vocab_size=tokenizer.vocab_size,tokenizer=tokenizer).to(device)
    #lr_scheduler
    opt=optim.Adam(model.parameters(),lr=1e-3)
    best_val=0
    #steps per epoch
    for e in range(5):
        if e == 3:
            opt.param_groups[0]["lr"] = 1e-4
        # test_acc,train_acc,test_loss,train_loss=epoch(test_load,train_load,model,opt)
        # train_acc, train_loss=epoch(test_load,train_load,model,opt)
        # test_acc, test_loss=epoch(test_load,model,opt)
        train_acc, train_loss=epoch2(train_load,model,opt)
        all_trainacc_history.append(train_acc)
        all_trainloss_history.append(train_loss)
        val_acc, val_loss=epoch2(val_load,model)
        all_normal_acc.append(val_acc)
        all_normal_loss.append(val_loss)
        global TEST_GAUSSIAN
        TEST_GAUSSIAN=[True,3]
        gaus_acc, gaus_loss=epoch2(val_load,model)
        all_gaus_acc.append(gaus_acc)
        all_gaus_loss.append(gaus_loss)
        
        TEST_GAUSSIAN=[False,0]
        global PGD_TEST
        PGD_TEST=True
        pgd_acc, pgd_loss=epoch2(val_load,model)
        all_pgd_acc.append(pgd_acc)
        all_pgd_loss.append(pgd_loss)
        PGD_TEST=False
        global WORD_DROP_TEST
        WORD_DROP_TEST=[True,0.3]
        drop_acc, drop_loss=epoch2(val_load,model)
        all_drop_acc.append(drop_acc)
        all_drop_loss.append(drop_loss)
        WORD_DROP_TEST=[False,0]
        
        
        print(f"Test Accuracy:{val_acc}, Train Accuracy:{train_acc}, Test Loss:{val_loss}, Train Loss: {train_loss}")
        print(f"gaus Test Accuracy:{gaus_acc}")
        print(f"pgd Test Accuracy:{pgd_acc}")
        print(f"drop Test Accuracy:{drop_acc}")
        #claude
        if val_acc > best_val:
            best_val = val_acc
            best_val_acc=val_acc
            best_val_gaus=gaus_acc
            best_val_pgd=pgd_acc
            best_val_drop=drop_acc
            file_path="best_deq_transformer_"+file_name+".pt"
            save_path = os.path.join("trained_model", file_path)
            # torch.save(model.state_dict(), 'best_deq_transformer_sst2.pt')
            torch.save(model.state_dict(), save_path)
    results = {
        'train_acc': all_trainacc_history,
        'train_loss': all_trainloss_history,
        'best_accuracy_test': float(max(all_normal_acc)),
        'all_accuracy_test':all_normal_acc,
        'all_loss_test':all_normal_loss,
        'best_accuracy_test_gaus': float(max(all_gaus_acc)),
        'all_accuracy_test_gaus':all_gaus_acc,
        'all_loss_test_gaus':all_gaus_loss,
        'best_accuracy_test_pgd': float(max(all_pgd_acc)),
        'all_accuracy_test_pgd':all_pgd_acc,
        'all_loss_test_pgd':all_pgd_loss,
        'best_accuracy_test_drop': float(max(all_drop_acc)),
        'all_accuracy_test_drop':all_drop_acc,
        'all_loss_test_drop':all_drop_loss,
        "best_val_acc":best_val_acc,
        "best_val_gaus":best_val_gaus,
        "best_val_pgd":best_val_pgd,
        "best_val_drop":best_val_drop
    }
    file_path=f'trained_metrics/training_metrics_sst_{file_name}.json'
    with open(file_path, 'w') as f:
        json.dump(results, f, indent=4)
    print("✓ Saved to training_metrics.json")

# driver()
# for gaussian_noise in [0.01,0.1,0.5]:
#     TRAIN_GAUSSIAN=[True,gaussian_noise]
#     driver(file_name=f"gaus_{gaussian_noise}".replace('.', '_'))
#     TRAIN_GAUSSIAN=[False,0]
# for jac in [0.1,0.5]:
#     JACOBIAN=True
#     JACOBIAN_REG=jac
#     driver(file_name=f"Jac_{jac}".replace('.', '_'))
#     JACOBIAN=False
#     JACOBIAN_REG=0
PGD_TRAIN=True
driver(file_name="pgd_0.1_10_0.01")
PGD_TRAIN=False

# for drop in [0.05,0.1,0.2]:
#     WORD_DROP_TRAIN = [True,drop]
#     driver(file_name=f"word_drop_{drop}".replace('.', '_'))
#     WORD_DROP_TRAIN = [False,0]



