import argparse, cv2, numpy as np
from pathlib import Path

def order_points(p):
    p=np.asarray(p,dtype="float32"); s=p.sum(axis=1); d=np.diff(p,axis=1).ravel()
    return np.array([p[np.argmin(s)],p[np.argmin(d)],p[np.argmax(s)],p[np.argmax(d)]],dtype="float32")
def scan(path,out):
    im=cv2.imread(str(path))
    if im is None: raise FileNotFoundError(path)
    ratio=im.shape[0]/900; small=cv2.resize(im,(int(im.shape[1]/ratio),900)) if im.shape[0]>900 else im.copy()
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY); blur=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(blur,50,150); cnts,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    quad=None
    for c in sorted(cnts,key=cv2.contourArea,reverse=True)[:10]:
        peri=cv2.arcLength(c,True); a=cv2.approxPolyDP(c,.02*peri,True)
        if len(a)==4 and cv2.contourArea(a)>0.12*small.shape[0]*small.shape[1]: quad=a.reshape(4,2); break
    if quad is None: raise RuntimeError("Page not found. Improve contrast or provide a clearer image.")
    q=order_points(quad)*ratio; tl,tr,br,bl=q
    w=int(max(np.linalg.norm(br-bl),np.linalg.norm(tr-tl))); h=int(max(np.linalg.norm(tr-br),np.linalg.norm(tl-bl)))
    dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],dtype="float32")
    warped=cv2.warpPerspective(im,cv2.getPerspectiveTransform(q,dst),(w,h))
    gray=cv2.cvtColor(warped,cv2.COLOR_BGR2GRAY)
    clean=cv2.adaptiveThreshold(cv2.GaussianBlur(gray,(5,5),0),255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,21,10)
    Path(out).parent.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(out),clean); return clean
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("-o","--output",default="data/output/scan.png"); a=p.parse_args(); scan(a.image,a.output); print("Saved:",a.output)
