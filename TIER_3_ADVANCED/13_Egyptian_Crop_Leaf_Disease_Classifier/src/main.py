import argparse, torch
from torchvision import datasets, transforms, models
from torch import nn
from torch.utils.data import DataLoader
def train(data,epochs=5):
 tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor()])
 ds=datasets.ImageFolder(data,transform=tf); loader=DataLoader(ds,batch_size=16,shuffle=True)
 model=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
 model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,len(ds.classes)); device="cuda" if torch.cuda.is_available() else "cpu"; model.to(device)
 opt=torch.optim.Adam(model.parameters(),lr=1e-4); lossfn=nn.CrossEntropyLoss()
 for ep in range(epochs):
  model.train(); total=0
  for x,y in loader:
   x,y=x.to(device),y.to(device); opt.zero_grad(); loss=lossfn(model(x),y); loss.backward(); opt.step(); total+=loss.item()
  print(f"epoch {ep+1}: train_loss={total/max(1,len(loader)):.4f}")
 torch.save({"state_dict":model.state_dict(),"classes":ds.classes},"leaf_model.pth")
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("imagefolder"); p.add_argument("--epochs",type=int,default=5); a=p.parse_args(); train(a.imagefolder,a.epochs)
