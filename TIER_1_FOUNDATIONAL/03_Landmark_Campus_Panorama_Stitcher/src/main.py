import argparse, cv2, numpy as np
def stitch(a,b):
    g1=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY); g2=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY); orb=cv2.ORB_create(5000)
    k1,d1=orb.detectAndCompute(g1,None); k2,d2=orb.detectAndCompute(g2,None)
    if d1 is None or d2 is None: raise RuntimeError("Not enough features")
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d2,k=2); good=[m for m,n in pairs if m.distance<.75*n.distance]
    if len(good)<8: raise RuntimeError(f"Only {len(good)} good matches; capture more overlap")
    p1=np.float32([k1[m.queryIdx].pt for m in good]); p2=np.float32([k2[m.trainIdx].pt for m in good]); H,mask=cv2.findHomography(p2,p1,cv2.RANSAC,4)
    if H is None: raise RuntimeError("Homography estimation failed")
    h1,w1=a.shape[:2]; h2,w2=b.shape[:2]; corners=cv2.perspectiveTransform(np.float32([[[0,0],[0,h2],[w2,h2],[w2,0]]]),H)[0]
    allc=np.vstack((corners,[[0,0],[0,h1],[w1,h1],[w1,0]])); mn=np.floor(allc.min(0)).astype(int); mx=np.ceil(allc.max(0)).astype(int)
    T=np.array([[1,0,-mn[0]],[0,1,-mn[1]],[0,0,1]],float); canvas=cv2.warpPerspective(b,T@H,(mx[0]-mn[0],mx[1]-mn[1])); canvas[-mn[1]:h1-mn[1],-mn[0]:w1-mn[0]]=a
    return canvas
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("left"); p.add_argument("right"); p.add_argument("-o","--output",default="data/output/panorama.jpg"); x=p.parse_args(); im=stitch(cv2.imread(x.left),cv2.imread(x.right)); cv2.imwrite(x.output,im); print("Saved",x.output)
