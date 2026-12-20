import argparse, cv2, numpy as np
def process(video,out):
 cap=cv2.VideoCapture(video); bg=cv2.createBackgroundSubtractorMOG2(history=500,varThreshold=40); kernel=np.ones((5,5),np.uint8); counts=0; prev=set(); writer=None
 while True:
  ok,f=cap.read()
  if not ok: break
  mask=bg.apply(f); mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel); mask=cv2.dilate(mask,kernel,iterations=2)
  cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); centers=set()
  for c in cnts:
   if cv2.contourArea(c)<900: continue
   x,y,w,h=cv2.boundingRect(c); cx=x+w//2; cy=y+h//2; centers.add((cx,cy)); cv2.rectangle(f,(x,y),(x+w,y+h),(0,255,0),2)
  line=f.shape[0]//2
  if any(y<line for x,y in prev) and any(y>=line for x,y in centers): counts+=1
  prev=centers; cv2.line(f,(0,line),(f.shape[1],line),(255,0,0),2); cv2.putText(f,f"Crossings: {counts}",(20,40),0,1,(0,255,255),2)
  if writer is None: writer=cv2.VideoWriter(out,cv2.VideoWriter_fourcc(*"mp4v"),cap.get(5) or 25,(f.shape[1],f.shape[0]))
  writer.write(f)
 cap.release()
 if writer: writer.release()
 print("Approximate crossings:",counts)
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("video"); p.add_argument("-o","--output",default="data/output/vehicle_count.mp4"); a=p.parse_args(); process(a.video,a.output)
