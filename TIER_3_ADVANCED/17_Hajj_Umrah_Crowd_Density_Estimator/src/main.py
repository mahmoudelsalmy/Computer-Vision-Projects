import argparse, cv2, numpy as np
def density_map(path):
 im=cv2.imread(path)
 if im is None: raise FileNotFoundError(path)
 g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); edges=cv2.Canny(g,40,120)
 # This is an edge-density proxy, NOT a validated people count or safety assessment.
 density=cv2.GaussianBlur(edges.astype(np.float32)/255,(0,0),sigmaX=25)
 heat=cv2.applyColorMap(np.uint8(255*density/(density.max()+1e-6)),cv2.COLORMAP_JET)
 overlay=cv2.addWeighted(im,.65,heat,.35,0); return overlay,float(density.mean())
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("-o","--output",default="data/output/density_proxy.jpg"); a=p.parse_args(); vis,score=density_map(a.image); cv2.imwrite(a.output,vis); print(f"Edge-density proxy={score:.4f}; not a crowd count or safety decision.")
