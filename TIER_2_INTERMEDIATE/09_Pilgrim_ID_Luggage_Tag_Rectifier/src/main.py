import argparse, cv2, numpy as np
def enhance(path,out):
 im=cv2.imread(path)
 if im is None: raise FileNotFoundError(path)
 lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab); clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)); l=clahe.apply(l)
 enhanced=cv2.cvtColor(cv2.merge((l,a,b)),cv2.COLOR_LAB2BGR)
 # Gray-world white balance
 avg=enhanced.mean(axis=(0,1)); gray=avg.mean(); balanced=np.clip(enhanced*(gray/(avg+1e-6)),0,255).astype(np.uint8)
 cv2.imwrite(out,balanced); return balanced
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("-o","--output",default="data/output/enhanced.jpg"); a=p.parse_args(); enhance(a.image,a.output); print("Saved",a.output)
