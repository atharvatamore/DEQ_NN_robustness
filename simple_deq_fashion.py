import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
from tqdm import tqdm
import os
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import json
import csv
import copy

TRAIN_GAUSSIAN=[False,0]
TEST_GAUSSIAN=[True,1]
VAL_GAUSSIAN=[False,0]
JACOBIAN=False
JACOBIAN_REG=0
PGD_TRAIN=False
PGD_TEST=False

SERIALIZED_SMOOTHING = False
SERIALIZED_NOISE_STD = 0
# SERIALIZED_STRATEGY = 'average'


device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    
class TanhNewtonImplicitLayer(nn.Module):
    def __init__(self, out_features, tol = 1e-4, max_iter=50):
        super().__init__()
        self.linear = nn.Linear(out_features, out_features, bias=False)
        self.tol = tol
        self.max_iter = max_iter
  
    def forward(self, x):
        # Run Newton's method outside of the autograd framework
        with torch.no_grad():
            z = torch.tanh(x)
            self.iterations = 0
            
            #trial
            z_history=[]
            
            while self.iterations < self.max_iter:
                #trial
                if SERIALIZED_SMOOTHING and self.training:
                    z_variance=z+SERIALIZED_NOISE_STD*torch.randn_like(z)
                else:
                    z_variance=z
                
                if SERIALIZED_SMOOTHING and self.training:
                    z_history.append(z_variance.clone())
                
                z_linear = self.linear(z_variance) + x
                # z_linear = self.linear(z) + x
                g = z - torch.tanh(z_linear)
                self.err = torch.norm(g)
                if self.err < self.tol:
                    break

                # newton step
                # J = torch.eye(z.shape[1])[None,:,:] - (1 / torch.cosh(z_linear)**2)[:,:,None]*self.linear.weight[None,:,:]
                # z = z - torch.linalg.solve(g[:,:,None], J)[0][:,:,0]
                J = torch.eye(z.shape[1], device=z.device)[None,:,:] - (1 / torch.cosh(z_linear)**2)[:,:,None] * self.linear.weight[None,:,:]
                delta = torch.linalg.solve(J, g[:,:,None])
                z = z - delta[:,:,0]
                self.iterations += 1
            if SERIALIZED_SMOOTHING and len(z_history)>0:
                k=min(10,len(z_history))
                z=torch.stack(z_history[-k:]).mean(dim=0)
    
        # reengage autograd and add the gradient hook
        z = torch.tanh(self.linear(z) + x)
        # z.register_hook(lambda grad : torch.linalg.solve(grad[:,:,None], J.transpose(1,2))[0][:,:,0])
        z.register_hook(lambda grad: torch.linalg.solve(J.transpose(1,2), grad[:,:,None])[:,:,0])

        return z


class DEQ(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.fully_connected=nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 100),
            TanhNewtonImplicitLayer(100, max_iter=200,tol=1e-4),
            nn.Linear(100,10)
            
        )
    def forward(self,x):
        x=self.fully_connected(x)
        return x

def prep_data(train_gaus=[False,0],val_gaus=[False,0]):
    train_list=[
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ]
    test_list=[
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ]
    val_list=[
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ]
    
    if train_gaus[0]:
        train_list.append(transforms.Lambda(lambda x : x + np.sqrt(train_gaus[1])*torch.randn_like(x)))
    # if test_gaus[0]:
    #     test_list.append(transforms.Lambda(lambda x : x + np.sqrt(test_gaus[1])*torch.randn_like(x)))
    if val_gaus[0]:
        val_list.append(transforms.Lambda(lambda x : x + np.sqrt(val_gaus[1])*torch.randn_like(x)))


    train_data=datasets.FashionMNIST(".",train=True,download=True,transform=transforms.Compose(train_list))
    test_data=datasets.FashionMNIST(".",train=False,download=True,transform=transforms.Compose(test_list))

    train_data,val_data_temp=random_split(train_data,[54000,6000])
    val_data=datasets.FashionMNIST(".",train=True,download=True,transform=transforms.Compose(val_list))
    val_data = torch.utils.data.Subset(val_data, val_data_temp.indices)
    train_load=DataLoader(train_data,100,True)
    test_load=DataLoader(test_data,100,False)
    val_load=DataLoader(val_data,100,False)
    
    test_list_gaus = test_list + [transforms.Lambda(lambda x : x + np.sqrt(TEST_GAUSSIAN[1])*torch.randn_like(x))]
    test_data_gaus=datasets.FashionMNIST(".",train=False,download=True,transform=transforms.Compose(test_list_gaus))
    test_gaus_load=DataLoader(test_data_gaus,100,False)
    
    return train_load, test_load,val_load,test_gaus_load
# def epoch(test_load,train_load,model,opt):
#     model.train()
#     for i,data in enumerate(train_load):
#         X,y=data
#         X,y=X.to(device),y.to(device)
#         opt.zero_grad()
#         forward=model(X)
#         losses=nn.CrossEntropyLoss()(forward, y)
            
#         losses.backward()
#         opt.step()
#     correct_train=0
#     total_train=0
#     loss_train=0.0
#     train_loss=0
#     #training data loss and accuracy
#     model.eval()
#     with torch.no_grad():
#         for i,data in enumerate(train_load):
#             X,y=data
#             X,y=X.to(device),y.to(device)
#             forward=model(X)
#             losses=nn.CrossEntropyLoss()(forward, y)
#             loss_train+=losses.item()
#             pred=forward.argmax(dim=1)
#             correct_train+=(pred==y).sum().item()
#             total_train+=y.size(0)
#     train_loss=loss_train/len(train_load)
#     train_acc=correct_train/total_train
    
#     correct=0
#     total=0
#     test_loss=0
#     test_acc=0
    
#     #test data loss and accuracy
#     with torch.no_grad():
#         run_loss=0.0
#         for i,data in enumerate(test_load):
#             X,y=data
#             X,y=X.to(device),y.to(device)
#             forward=model(X)
#             losses=nn.CrossEntropyLoss()(forward, y)
#             run_loss+=losses.item()
#             pred=forward.argmax(dim=1)
#             correct+=(pred==y).sum().item()
#             total+=y.size(0)
#         test_loss=run_loss/len(test_load)
#     test_acc=correct/total
    
#     print(test_acc,train_acc,test_loss,train_loss)
#     return test_acc,train_acc,test_loss,train_loss
def pgd(X,y,model,error,max_iter,a):
    pgd_x=X.clone().detach()+torch.empty_like(X).uniform_(-error,error)
    img_min=(-0.2860)/0.3530
    img_max=(1-0.2860)/0.3530
    pgd_x = pgd_x.clamp(img_min, img_max)
    
    for i in range(max_iter):
        pgd_x.requires_grad_(True)
        output=model(pgd_x)
        loss = nn.CrossEntropyLoss()(output, y)
        grad=torch.autograd.grad(loss,pgd_x)[0]
        pgd_x=pgd_x.detach()+a*grad.sign()
        pgd_x=torch.min(torch.max(pgd_x,X-error),X+error)
        pgd_x =pgd_x.clamp(img_min, img_max)
    return pgd_x.detach()

def epoch2(loader, model, opt=None,use_pgd_test=False):
    total_loss, total_err=0,0
    model.eval() if opt is None else model.train()
    for X, y in tqdm(loader, leave=False):
        X, y = X.to(device), y.to(device)
        if PGD_TRAIN and opt is not None:
            X=pgd(X,y,model,0.1,10,0.01)
        if use_pgd_test and opt is None:
            X=pgd(X,y,model,0.1,10,0.01) 
        if JACOBIAN and opt is not None:
            X.requires_grad_(True)
        logits_clean = model(X)
        loss_clean = nn.CrossEntropyLoss()(logits_clean, y)
        # Jacobian regularization on logits wrt input
        
        loss = loss_clean
        if JACOBIAN and opt is not None:
            rand_v=torch.randn_like(logits_clean)
            rand_v=rand_v/torch.norm(rand_v,dim=1,keepdim=True)
            
            jacobian_approx=torch.autograd.grad(
                inputs=X,
                outputs=logits_clean,
                grad_outputs=rand_v,
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            
            loss=loss+ JACOBIAN_REG * ((jacobian_approx**2).sum())/X.shape[0]
        yp = logits_clean.detach()  # for accuracy
        
        if opt:
            opt.zero_grad()
            loss.backward()
            if sum(torch.sum(torch.isnan(p.grad)) for p in model.parameters()) == 0:
                opt.step()
        
        total_err += (yp.max(dim=1)[1] != y).sum().item()
        total_loss += loss.item() * X.shape[0]
        
    
    error_rate = total_err / len(loader.dataset)
    accuracy = (1 - error_rate) * 100
    avg_loss = total_loss / len(loader.dataset)
    
    
    return accuracy, avg_loss

#claude
# def epoch2_with_smoothing(loader, model, n_samples=10, noise_std=0.25):
#     """
#     Test with randomized smoothing - average predictions over multiple noisy samples
#     """
#     total_loss, total_err = 0, 0
#     model.eval()
    
#     # Disable all gradient computation globally
#     with torch.no_grad():
#         for X, y in tqdm(loader, leave=False, desc="Smoothing test"):
#             X, y = X.to(device), y.to(device)
#             batch_size = X.shape[0]
            
#             # Store predictions for each sample
#             all_logits = []
            
#             # Process each noisy sample
#             for _ in range(n_samples):
#                 noise = noise_std * torch.randn_like(X)
#                 X_noisy = X + noise
                
#                 logits = model(X_noisy)
#                 all_logits.append(logits)
            
#             # Stack and average logits
#             logits_stacked = torch.stack(all_logits)  # [n_samples, batch_size, num_classes]
#             logits_avg = logits_stacked.mean(dim=0)    # [batch_size, num_classes]
            
#             # Calculate loss and accuracy
#             loss = nn.CrossEntropyLoss()(logits_avg, y)
#             pred = logits_avg.argmax(dim=1)
            
#             total_err += (pred != y).sum().item()
#             total_loss += loss.item() * batch_size
    
#     error_rate = total_err / len(loader.dataset)
#     accuracy = (1 - error_rate) * 100
#     avg_loss = total_loss / len(loader.dataset)
    
#     return accuracy, avg_loss
def driver(file_name="normal"):
    os.makedirs(f"plots/{file_name}",exist_ok=True)
    train_load,test_load,val_load,test_gaus_load=prep_data(train_gaus=TRAIN_GAUSSIAN,val_gaus=VAL_GAUSSIAN)
    avg_acc=0
    avg_gaus_acc=0
    avg_pgd_acc=0
    avg_smooth_acc=0
    all_normal_acc=[]
    all_normal_loss=[]
    all_gaus_acc=[]
    all_gaus_loss=[]
    all_pgd_acc=[]
    all_pgd_loss=[]
    # all_smooth_acc=[]
    # all_smooth_loss=[]
    
    best_acc=0
    all_trainacc_history=[]
    all_valacc_history=[]
    all_trainloss_history=[]
    all_valloss_history=[]
    for i in range(3):
        model=DEQ().to(device)
        current_best_model=None
        # train_gaussian=[fal,1]
        # test_gaussian=[True,1]
        
        # Test random model before any training
        # random_acc, _ = epoch2(train_load, model, opt=None)
        # print(f"Random model accuracy: {random_acc}%")
        opt=optim.SGD(model.parameters(),lr=0.1)
        #steps per epoch
        best_val=0
        
        trainacc_history=[]
        valacc_history=[]
        trainloss_history=[]
        valloss_history=[]
        for e in range(5):
            if e == 3:
                opt.param_groups[0]["lr"] = 1e-2
            # test_acc,train_acc,test_loss,train_loss=epoch(test_load,train_load,model,opt)
            # train_acc, train_loss=epoch(test_load,train_load,model,opt)
            # test_acc, test_loss=epoch(test_load,model,opt)
            train_acc, train_loss=epoch2(train_load,model,opt)
            # test_acc, test_loss=epoch2(test_load,model)
            val_acc,val_loss=epoch2(val_load,model)
            
            trainacc_history.append(train_acc)
            valacc_history.append(val_acc)
            trainloss_history.append(train_loss)
            valloss_history.append(val_loss)
            print(f"Val Accuracy:{val_acc}, Train Accuracy:{train_acc}, Val Loss:{val_loss}, Train Loss: {train_loss}")
            if val_acc>best_acc:
                best_acc=val_acc
                file_path="best_deq_fashion_mnist_"+file_name+".pt"
                save_path = os.path.join("trained_model", file_path)
                torch.save(model.state_dict(), save_path)
                
            if val_acc > best_val:
                current_best_model=copy.deepcopy(model)
                best_val=val_acc
                # save_path = os.path.join("trained_model", 'current_deq_fashion_mnist.pt')
                # torch.save(model.state_dict(), save_path)
        test_acc, test_loss=epoch2(test_load,current_best_model)
        print(f"Test Accuracy:{test_acc}, Test Loss:{test_loss}")
        avg_acc+=test_acc
        all_normal_acc.append(test_acc)
        all_normal_loss.append(test_loss)
        
        test_acc, test_loss=epoch2(test_gaus_load,current_best_model)
        print(f"Test gaus Accuracy:{test_acc}, Test gaus Loss:{test_loss}")
        avg_gaus_acc+=test_acc
        all_gaus_acc.append(test_acc)
        all_gaus_loss.append(test_loss)
        
        test_acc, test_loss=epoch2(test_load,current_best_model,use_pgd_test=True)
        print(f"Test pgd Accuracy:{test_acc}, Test pgd Loss:{test_loss}")
        avg_pgd_acc+=test_acc
        all_pgd_acc.append(test_acc)
        all_pgd_loss.append(test_loss)
        
        # test_acc, test_loss=epoch2_with_smoothing(test_load,current_best_model)
        # print(f"Test smooth Accuracy:{test_acc}, Test smooth Loss:{test_loss}")
        # avg_smooth_acc+=test_acc
        # all_smooth_acc.append(test_acc)
        # all_smooth_loss.append(test_loss)
        
        best_val=0
        
        all_trainacc_history.append(trainacc_history)
        all_valacc_history.append(valacc_history)
        all_valloss_history.append(valloss_history)
        all_trainloss_history.append(trainloss_history)
        trainacc_history=[]
        valacc_history=[]
        trainloss_history=[]
        valloss_history=[]
    print("average_accuracy",avg_acc/3,"best_accuracy",max(all_normal_acc))
    print("average_gaus_accuracy",avg_gaus_acc/3,"best_gaus_accuracy",max(all_gaus_acc))
    print("average_pgd_accuracy",avg_pgd_acc/3,"best_pgd_accuracy",max(all_pgd_acc))
    for m in range(3):
        plt.plot(range(5),all_valacc_history[m],marker="o",label=f"run {m+1}")
    plt.title("val accuracy vs the number of epochs")
    plt.xlabel("epochs")
    plt.ylabel("val accuracy")
    plt.savefig(f'plots/{file_name}/val_accuracy.png', dpi=300, bbox_inches='tight')
    # plt.show()
    
    
    for m in range(3):
        plt.plot(range(5),all_trainacc_history[m],marker="o",label=f"run {m+1}")
    plt.title("training accuracy vs the number of epochs")
    plt.xlabel("epochs")
    plt.ylabel("training accuracy")
    plt.savefig(f'plots/{file_name}/train_accuracy.png', dpi=300, bbox_inches='tight')
    # plt.show()
    
    
    for m in range(3):
        plt.plot(range(5),all_valloss_history[m],marker="o",label=f"run {m+1}")
    plt.title("val loss vs the number of epochs")
    plt.xlabel("epochs")
    plt.ylabel("val loss")
    plt.savefig(f'plots/{file_name}/val_loss.png', dpi=300, bbox_inches='tight')
    # plt.show()
    
    
    for m in range(3):
        plt.plot(range(5),all_trainloss_history[m],marker="o",label=f"run {m+1}")
    plt.title("training loss vs the number of epochs")
    plt.xlabel("epochs")
    plt.ylabel("training loss")
    plt.savefig(f'plots/{file_name}/train_loss.png', dpi=300, bbox_inches='tight')
    # plt.show()
    
    
    #claude
    results = {
        'train_acc': all_trainacc_history,
        'val_acc': all_valacc_history,
        'train_loss': all_trainloss_history,
        'val_loss': all_valloss_history,
        'avg_accuracy_test': float(avg_acc/3),
        'best_accuracy_test': float(max(all_normal_acc)),
        'all_accuracy_test':all_normal_acc,
        'all_loss_test':all_normal_loss,
        'avg_accuracy_test_gaus': float(avg_gaus_acc/3),
        'best_accuracy_test_gaus': float(max(all_gaus_acc)),
        'all_accuracy_test_gaus':all_gaus_acc,
        'all_loss_test_gaus':all_gaus_loss,
        'avg_accuracy_test_pgd': float(avg_pgd_acc/3),
        'best_accuracy_test_pgd': float(max(all_pgd_acc)),
        'all_accuracy_test_pgd':all_pgd_acc,
        'all_loss_test_pgd':all_pgd_loss,
        'avg_accuracy_test_smooth': float(avg_smooth_acc/3),
        # 'best_accuracy_test_smooth': float(max(all_smooth_acc)),
        # 'all_accuracy_test_smooth':all_smooth_acc,
        # 'all_loss_test_smooth':all_smooth_loss,
    }
    file_path=f'trained_metrics/training_metrics_fashion_{file_name}.json'
    with open(file_path, 'w') as f:
        json.dump(results, f, indent=4)
    print("✓ Saved to training_metrics.json")
    
    
driver()
for gaussian_noise in [0.01,0.1,0.5]:
    TRAIN_GAUSSIAN=[True,gaussian_noise]
    driver(file_name=f"gaus_{gaussian_noise}".replace('.', '_'))
    TRAIN_GAUSSIAN=[False,0]
for jac in [0.001,0.01,0.05,0.1,0.5]:
    JACOBIAN=True
    JACOBIAN_REG=jac
    driver(file_name=f"Jac_{jac}".replace('.', '_'))
    JACOBIAN=False
    JACOBIAN_REG=0

PGD_TRAIN=True
driver(file_name="pgd_0.1_10_0.01")
PGD_TRAIN=False

for smooth in [0.01,0.05,0.1,0.2]:
    SERIALIZED_SMOOTHING = True
    SERIALIZED_NOISE_STD = smooth
    driver(file_name=f"smooth_{smooth}".replace('.', '_'))
    SERIALIZED_SMOOTHING = False
    SERIALIZED_NOISE_STD = 0