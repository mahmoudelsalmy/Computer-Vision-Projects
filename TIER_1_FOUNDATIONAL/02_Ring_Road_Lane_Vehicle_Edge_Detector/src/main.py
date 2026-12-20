import argparse, cv2, numpy as np
def detect(frame):
    h,w=frame.shape[:2]; gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),50,150)
    mask=np.zeros_like(edges); poly=np.array([[(int(.08*w),h),(int(.43*w),int(.58*h)),(int(.57*w),int(.58*h)),(int(.95*w),h)]])
    cv2.fillPoly(mask,poly,255); roi=cv2.bitwise_and(edges,mask)
    lines=cv2.HoughLinesP(roi,1,np.pi/180,45,minLineLength=35,maxLineGap=100); out=frame.copy()
    left=[]; right=[]
    if lines is not None:
      for x1,y1,x2,y2 in lines[:,0]:
        if x2==x1: continue
        slope=(y2-y1)/(x2-x1); (left if slope<0 else right).append((x1,y1,x2,y2))
      for group in (left,right):
        if group:
          pts=np.array([(x,y) for x1,y1,x2,y2 in group for x,y in ((x1,y1),(x2,y2))]); vx,vy,x0,y0=cv2.fitLine(pts,cv2.DIST_L2,0,.01,.01).flatten()
          yb=h; yt=int(.60*h); xb=int(x0+(yb-y0)*vx/vy); xt=int(x0+(yt-y0)*vx/vy); cv2.line(out,(xb,yb),(xt,yt),(0,255,0),6)
    return out,roi
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("video"); p.add_argument("--output",default="data/output/lanes.mp4"); a=p.parse_args(); cap=cv2.VideoCapture(a.video); writer=None
 while True:
  ok,f=cap.read()
  if not ok: break
  vis,_=detect(f)
  if writer is None: writer=cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*"mp4v"),cap.get(cv2.CAP_PROP_FPS) or 25,(vis.shape[1],vis.shape[0]))
  writer.write(vis)
 if writer: writer.release()
 cap.release(); print("Saved",a.output)
