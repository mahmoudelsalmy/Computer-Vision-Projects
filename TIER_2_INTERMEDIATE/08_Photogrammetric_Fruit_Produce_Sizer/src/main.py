import argparse, cv2, numpy as np
def measure(path,reference_width_mm,reference_pixel_width):
 im=cv2.imread(path)
 if im is None: raise FileNotFoundError(path)
 hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); mask=cv2.inRange(hsv,np.array([5,35,30]),np.array([35,255,255]))
 mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 scale=reference_width_mm/reference_pixel_width; rows=[]
 for c in sorted(cnts,key=cv2.contourArea,reverse=True):
  if cv2.contourArea(c)<500: continue
  rect=cv2.minAreaRect(c); w,h=rect[1]; rows.append({"width_mm":round(max(w,h)*scale,1),"height_mm":round(min(w,h)*scale,1),"area_mm2":round(cv2.contourArea(c)*scale**2,1)})
 return im,rows
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--reference-width-mm",type=float,required=True); p.add_argument("--reference-pixels",type=float,required=True); a=p.parse_args()
 _,r=measure(a.image,a.reference_width_mm,a.reference_pixels); print(r)
