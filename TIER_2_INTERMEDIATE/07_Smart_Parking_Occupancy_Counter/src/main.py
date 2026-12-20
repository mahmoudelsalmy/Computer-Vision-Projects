import argparse, cv2, json, numpy as np
def classify(frame,polygons,threshold=18):
 gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); results=[]; vis=frame.copy()
 for i,poly in enumerate(polygons):
  mask=np.zeros(gray.shape,np.uint8); pts=np.array(poly,np.int32); cv2.fillPoly(mask,[pts],255)
  roi=cv2.bitwise_and(gray,gray,mask=mask); edges=cv2.Canny(roi,60,140); density=np.count_nonzero(edges)/max(1,np.count_nonzero(mask))
  occupied=density>threshold/1000; results.append({"bay":i+1,"occupied":bool(occupied),"edge_density":round(float(density),4)})
  cv2.polylines(vis,[pts],True,(0,0,255) if occupied else (0,255,0),2)
 return vis,results
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("video"); p.add_argument("--rois",required=True,help="JSON list of polygon point lists"); a=p.parse_args()
 polys=json.load(open(a.rois)); cap=cv2.VideoCapture(a.video); counts=[]
 while True:
  ok,f=cap.read()
  if not ok: break
  _,r=classify(f,polys); counts.append(r)
 cap.release(); print("Processed frames:",len(counts)); print("Last frame:",counts[-1] if counts else [])
