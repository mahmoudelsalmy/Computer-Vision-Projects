import argparse, torch
from torchvision import datasets,transforms,models
from torch import nn
from torch.utils.data import DataLoader
def train(data,epochs=5):
 tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor()])
 ds=datasets.ImageFolder(data,transform=tf); loader=DataLoader(ds,batch_size=16,shuffle=True)
 model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT); model.fc=nn.Linear(model.fc.in_features,len(ds.classes))
 dev="cuda" if torch.cuda.is_available() else "cpu"; model.to(dev); opt=torch.optim.Adam(model.parameters(),lr=1e-4); lossfn=nn.CrossEntropyLoss()
 for ep in range(epochs):
  model.train(); loss_sum=0
  for x,y in loader:
   x,y=x.to(dev),y.to(dev); opt.zero_grad(); loss=lossfn(model(x),y); loss.backward(); opt.step(); loss_sum+=loss.item()
  print(f"epoch {ep+1}: train_loss={loss_sum/max(1,len(loader)):.4f}")
 torch.save({"state_dict":model.state_dict(),"classes":ds.classes},"screening_model.pth")
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("imagefolder"); p.add_argument("--epochs",type=int,default=5); a=p.parse_args(); train(a.imagefolder,a.epochs)
 # Research/education only. Not a medical diagnosis or clinical screening device.
