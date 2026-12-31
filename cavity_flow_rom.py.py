import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from pathlib import Path



try:
    BASE=Path(__file__).resolve().parent
except NameError:                     
    BASE=Path.cwd()

# the dataset folder sits next to the script; to keep it elsewhere, set the environment variable CAVITY_DATA
data_dir=Path(os.environ.get("CAVITY_DATA",BASE/"cavity_flow_data"))


if not (data_dir/"up001.txt").exists():
    raise FileNotFoundError(f"Dataset not found in {data_dir}. Put the folder 'cavity_flow_data' next to this script.")

xy = np.loadtxt(data_dir / "xy.txt")
n_nodes=1681
n_snapshots=500

X=np.zeros((2*n_nodes,n_snapshots))
for k in range(1,n_snapshots+1):
    uv=np.loadtxt(data_dir/f"up{k:03d}.txt")
    X[:n_nodes,k-1]=uv[:,0]                
    X[n_nodes:,k-1]=uv[:,1]                 

xy=np.loadtxt(data_dir/"xy.txt")           
xg,yg=xy[:,0],xy[:,1]

print("Snapshot matrix shape:",X.shape)
print("All values finite:",np.isfinite(X).all())

# Settings and input

n_train=400                                 
r=5
t_eval=np.linspace(0.01,5.0,n_snapshots)
alpha1=5.0/3.0
alpha2=1.0/3.0
alpha=np.where(np.arange(n_snapshots)<250,alpha1,alpha2)

# Mean flow and plots with fluctuations

X_mean=X[:,:n_train].mean(axis=1,keepdims=True)
Xc=X-X_mean
print("size of X_mean",X_mean.shape)
print("size of Xc",Xc.shape)

xy=np.loadtxt(data_dir/"xy.txt")         
xg,yg=xy[:,0],xy[:,1]

u_m,v_m=X_mean[:n_nodes,0],X_mean[n_nodes:,0]
plt.figure(figsize=(5,4.5))
plt.tricontourf(xg,yg,np.hypot(u_m,v_m),20)
plt.colorbar(label="speed")
speed=np.hypot(u_m,v_m)
plt.quiver(xg[::4],yg[::4],u_m[::4],v_m[::4],angles="xy",scale_units="xy",scale=speed.max()/0.1,pivot="mid",width=0.003)
plt.xlim(-0.05,1.05) 
plt.ylim(-0.05,1.05)
plt.title("Mean flow")
plt.axis("equal")
plt.show()

ks=[10, 240, 400]                           
fig,ax=plt.subplots(2,3,figsize=(13,7))
for j, k in enumerate(ks):
    for i,(field, name) in enumerate([(X[:,k],"snapshot"),(Xc[:,k],"fluctuation")]):
        u,v=field[:n_nodes],field[n_nodes:]
        c=ax[i,j].tricontourf(xg,yg,np.hypot(u,v),20)
        ax[i,j].quiver(xg[::4],yg[::4],u[::4],v[::4])
        ax[i,j].set_title(f"{name},snapshot {k+1}")
        ax[i,j].set_aspect("equal")
        plt.colorbar(c,ax=ax[i,j])
plt.tight_layout()
plt.show()

# POD from the TRAINING snapshots only

phi,S,V_T=np.linalg.svd(Xc[:,:n_train],full_matrices=False)
phi_red=phi[:,:r]
A=phi_red.T@Xc                              
print("Energy captured by 5 modes, training data (%):",100*np.sum(S[:r]**2)/np.sum(S**2))

# Derivatives from the training snapshots only, one alpha regime at a time

A_dot=np.zeros((r,n_train))
A_dot[:,:250]=np.gradient(A[:,:250],t_eval[:250],axis=1)
A_dot[:,250:n_train]=np.gradient(A[:,250:n_train],t_eval[250:n_train],axis=1)

# Library: 5 linear + 15 unique quadratic + 1 input = 21 terms

iu=np.triu_indices(r)

def quad(a):
    return a[iu[0]]*a[iu[1]]

def library(a,alpha_value):
    return np.concatenate((a,quad(a),[alpha_value]))

terms=([f"a{i+1}" for i in range(r)]
       +[f"a{i+1}*a{l+1}" for i,l in zip(*iu)]
       +["alpha"])

Theta=np.vstack((A[:,:n_train],quad(A[:,:n_train]),alpha[:n_train])).T    
Y=A_dot.T                                                                   

column_norms=np.linalg.norm(Theta,axis=0)
Theta_norm=Theta/column_norms
derivative_norms=np.linalg.norm(Y,axis=0)
Y_norm=Y/derivative_norms

def back_to_original(Cs):
    return Cs/column_norms[:,None]*derivative_norms[None,:]

# The two solvers opInf and sindy

def fit(T,y,lam):                            
    return np.linalg.solve(T.T@T+lam*np.eye(T.shape[1]),T.T@y)

def opinf_ridge(lam):                        
    return back_to_original(fit(Theta_norm,Y_norm,lam))

def sindy_stlsq(threshold,lam=1e-2,max_iter=10):  
    Xi=fit(Theta_norm,Y_norm,lam)
    for i in range(max_iter):
        small=np.abs(Xi)<threshold
        Xi[small]=0.0
        for j in range(r):
            active=Xi[:,j]!=0
            if np.any(active):
                Xi[active,j]=fit(Theta_norm[:,active],Y_norm[:,j],lam)
    return back_to_original(Xi)
    
# Integrate the ROM (two segments)

def run_rom(C):
    def rhs(t,a,alpha_value):
        return C.T@library(a,alpha_value)
    seg1=solve_ivp(rhs,(t_eval[0],t_eval[249]),A[:,0],method="BDF",t_eval=t_eval[:250],args=(alpha1,),rtol=1e-7,atol=1e-9)
    if not seg1.success:
        return None
    seg2=solve_ivp(rhs,(t_eval[250],t_eval[-1]),A[:,250],method="BDF",t_eval=t_eval[250:],args=(alpha2,),rtol=1e-7,atol=1e-9)
    if not seg2.success:
        return None
    return np.hstack((seg1.y,seg2.y))
    print("size of integrated terms",np.hstack((seg1.y,seg2.y)).shape)
def split_errors(A_rom):
    X_rom=X_mean+phi_red@A_rom
    e_train=np.linalg.norm(X[:,:n_train]-X_rom[:,:n_train])/np.linalg.norm(X[:,:n_train])
    e_test=np.linalg.norm(X[:,n_train:]-X_rom[:,n_train:])/np.linalg.norm(X[:,n_train:])
    return e_train,e_test

e_train_floor,e_test_floor=split_errors(A)  
print(f"\n5-mode floor:  train = {100*e_train_floor:.3f} %   test = {100*e_test_floor:.3f} %")

# Sweeps: OpInf over lambda, SINDy over threshold

print("\nMethod               nonzero    train error    test error")
for lam in [1e-4,1e-3,1e-2,1e-1,1.0]:
    C=opinf_ridge(lam)
    A_rom=run_rom(C)
    name=f"OpInf lam={lam:g}"
    if A_rom is None:
        print(f"{name:20s} {np.count_nonzero(C):4d}      FAILED")
        continue
    e_tr,e_te=split_errors(A_rom)
    print(f"{name:20s} {np.count_nonzero(C):4d}      {100*e_tr:8.3f} %    {100*e_te:8.3f} %")

for thr in [0.001,0.01,0.015,0.02,0.03]:
    C=sindy_stlsq(thr)
    A_rom=run_rom(C)
    name=f"SINDy thr={thr:g}"
    if A_rom is None:
        print(f"{name:20s} {np.count_nonzero(C):4d}      FAILED")
        continue
    e_tr,e_te=split_errors(A_rom)
    print(f"{name:20s} {np.count_nonzero(C):4d}      {100*e_tr:8.3f} %    {100*e_te:8.3f} %")

# The two chosen models 

lam_chosen=1e-2
thr_chosen=1e-2

C_opinf=opinf_ridge(lam_chosen)
C_sindy=sindy_stlsq(thr_chosen)
A_opinf=run_rom(C_opinf)
A_sindy=run_rom(C_sindy)
print("size of A_opinf",A_opinf.shape)
print("size of A_sindy",A_sindy.shape)
if A_opinf is None or A_sindy is None:
    raise RuntimeError("A chosen model failed to integrate.")

X_opinf=X_mean+phi_red@A_opinf              
X_sindy=X_mean+phi_red@A_sindy

print("\nChosen models")
for name,A_rom,C in [("OpInf",A_opinf,C_opinf),("SINDy",A_sindy,C_sindy)]:
    e_tr,e_te=split_errors(A_rom)
    print(f"{name}: nonzero = {np.count_nonzero(C)} of {C.size}, "
          f"train = {100*e_tr:.3f} %, test = {100*e_te:.3f} %")

print("\nSINDy equations (threshold",thr_chosen,"):")
for j in range(r):
    print(f"\nda{j+1}/dt =",end="")
    for i,term in enumerate(terms):
        if C_sindy[i,j]!=0:
            print(f" {C_sindy[i,j]:+.3e}*{term}",end="")
print()

# Plot 1: POD coordinates and error per snapshot

from matplotlib.ticker import FuncFormatter, NullLocator, LogLocator

def per_snapshot_error(A_rom):
    return 100*np.linalg.norm(X-(X_mean+phi_red@A_rom),axis=0)/np.linalg.norm(X,axis=0)

plt.rcParams.update({"font.size":11,"axes.titlesize":12,"axes.labelsize":11})
fig,ax=plt.subplots(2,3,figsize=(15,8.2),constrained_layout=True)
snap=np.arange(1,n_snapshots+1)                      

for i in range(r):                                    
    a=ax.flat[i]
    a.axvspan(n_train,n_snapshots,color="green",alpha=0.07,label="test range")
    a.plot(snap,A[i,:],"k",lw=2.2,label="Ground truth")
    a.plot(snap,A_opinf[i,:],"--",color="tab:blue",lw=1.5,label="OpInf")
    a.plot(snap,A_sindy[i,:],"-.",color="tab:orange",lw=1.5,label="SINDy")
    a.axvline(250,color="red",ls=":",lw=1.5,label=r"$\alpha$ switch (snapshot 250)")
    a.axvline(n_train,color="green",ls=":",lw=1.5,label="end of fitted range (400)")
    a.set_title(f"POD coordinate $a_{i+1}$")
    a.set_xlabel("Snapshot index")
    a.set_xlim(0,n_snapshots)
    a.grid(True,alpha=0.4)

a=ax.flat[5]                                         
curves=[("5-mode floor",per_snapshot_error(A),"k","-",2.2),
        ("OpInf",per_snapshot_error(A_opinf),"tab:blue","--",1.5),
        ("SINDy",per_snapshot_error(A_sindy),"tab:orange","-.",1.5)]
a.axvspan(n_train,n_snapshots,color="green",alpha=0.07)
for name,e,c,ls,lw in curves:
    a.semilogy(snap,e,color=c,ls=ls,lw=lw,label=name)
a.axvline(250,color="red",ls=":",lw=1.5)
a.axvline(n_train,color="green",ls=":",lw=1.5)
a.yaxis.set_major_locator(LogLocator(base=10,subs=[1,2,3,5],numticks=15))  
a.yaxis.set_major_formatter(FuncFormatter(lambda y,_: f"{y:g}"))
a.yaxis.set_minor_locator(NullLocator())
a.set_title("Relative flow error per snapshot (%)")
a.set_xlabel("Snapshot index"); a.set_xlim(0,n_snapshots)
a.grid(True,which="major",alpha=0.4)
a.legend(loc="upper left",fontsize=10)

handles,labels=ax.flat[0].get_legend_handles_labels()  
fig.legend(handles,labels,loc="outside lower center",ncol=6,frameon=False)
plt.show()

# Plot 2: flow fields (ground truth, OpInf, SINDy and their differences)

def speed_of(field):
    return np.hypot(field[:n_nodes],field[n_nodes:])

def flow_figure(snapshot_numbers,heading,filename):
    nrow=len(snapshot_numbers)
    fig,ax=plt.subplots(nrow,5,figsize=(21,4.4*nrow),constrained_layout=True)
    ax=np.atleast_2d(ax)
    col_titles=["Ground truth","OpInf ROM","SINDy ROM"]

    for i,snap in enumerate(snapshot_numbers):
        k=snap-1                                              
        truth=X[:,k]
        fields=[truth,X_opinf[:,k],X_sindy[:,k]]
        errors=[X_opinf[:,k]-truth,X_sindy[:,k]-truth]
        names=["OpInf","SINDy"]
        where="train" if snap<=n_train else "test"

        vmax=speed_of(truth).max()                           
        emax=max(speed_of(e).max() for e in errors)           

        for j in range(3):                                    
            u,v=fields[j][:n_nodes],fields[j][n_nodes:]
            cs=ax[i,j].tricontourf(xg,yg,speed_of(fields[j]),levels=np.linspace(0,vmax,21),extend="max")
            ax[i,j].quiver(xg[::4],yg[::4],u[::4],v[::4],angles="xy",scale_units="xy",scale=vmax/0.1,pivot="mid",width=0.003)
            ax[i,j].set_title(f"{col_titles[j]}\nsnapshot {snap} ({where})",fontsize=13)
        fig.colorbar(cs,ax=ax[i,:3],shrink=0.8,label="speed")

        for j in range(2):                                    
            e=errors[j]
            pct=100*np.linalg.norm(e)/np.linalg.norm(truth)
            ce=ax[i,3+j].tricontourf(xg,yg,speed_of(e),levels=np.linspace(0,emax,21),cmap="magma")
            ax[i,3+j].set_title(f"{names[j]} error: {pct:.2f} %\nsnapshot {snap}",fontsize=13)
        fig.colorbar(ce,ax=ax[i,3:],shrink=0.8,label="size of the difference")

        for a in ax[i,:]:
            a.set_xlim(-0.02,1.02); a.set_ylim(-0.02,1.02)
            a.set_aspect("equal")
            a.set_xticks([0,1]); a.set_yticks([0,1])

    fig.suptitle(heading,fontsize=18)
    plt.show()

train_snaps=[11,261,n_train-9]                    
test_snaps=[n_train+11,n_train+51,n_snapshots]    
flow_figure(train_snaps,"TRAINING snapshots: ground truth vs ROMs","flow_train.png")
flow_figure(test_snaps,"TEST snapshots: ground truth vs ROMs","flow_test.png")

