import argparse, cv2, numpy as np
def isp(path,pattern="BG"):
 raw=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
 if raw is None: raise FileNotFoundError(path)
 code={"BG":cv2.COLOR_BAYER_BG2BGR,"GB":cv2.COLOR_BAYER_GB2BGR,"RG":cv2.COLOR_BAYER_RG2BGR,"GR":cv2.COLOR_BAYER_GR2BGR}[pattern]
 rgb=cv2.cvtColor(raw,code).astype(np.float32)/255
 means=rgb.mean(axis=(0,1)); target=means.mean(); wb=np.clip(rgb*(target/(means+1e-6)),0,1)
 gamma=np.power(wb,1/2.2); return (gamma*255).astype(np.uint8)
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("bayer_image"); p.add_argument("--pattern",choices=["BG","GB","RG","GR"],default="BG"); p.add_argument("-o","--output",default="data/output/isp.jpg"); a=p.parse_args(); cv2.imwrite(a.output,isp(a.bayer_image,a.pattern)); print("Saved",a.output)
