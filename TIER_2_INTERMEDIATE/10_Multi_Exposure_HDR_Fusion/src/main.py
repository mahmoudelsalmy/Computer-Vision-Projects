import argparse, cv2
def hdr(paths):
 imgs=[cv2.imread(p) for p in paths]
 if len(imgs)<3 or any(i is None for i in imgs): raise ValueError("Provide at least 3 readable exposures")
 times=__import__("numpy").array([1/16,1/4,1.0],dtype="float32") if len(imgs)==3 else __import__("numpy").geomspace(1/30,1/2,len(imgs)).astype("float32")
 merge=cv2.createMergeDebevec(); hdr_img=merge.process(imgs,times=times.copy())
 tonemap=cv2.createTonemapReinhard(gamma=1.5); ldr=tonemap.process(hdr_img); return (ldr*255).clip(0,255).astype("uint8")
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("images",nargs="+"); p.add_argument("-o","--output",default="data/output/hdr.jpg"); a=p.parse_args(); cv2.imwrite(a.output,hdr(a.images)); print("Saved",a.output)
