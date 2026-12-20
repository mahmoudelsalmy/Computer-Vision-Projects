import argparse, cv2, numpy as np
def segment(path,min_area=20):
 im=cv2.imread(path)
 if im is None: raise FileNotFoundError(path)
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
 n,labels,stats,cent=cv2.connectedComponentsWithStats(bw,8); boxes=[]
 for x,y,w,h,area in stats[1:]:
  if area>=min_area: boxes.append((x,y,w,h))
 boxes.sort(key=lambda b:b[0])
 crops=[bw[y:y+h,x:x+w] for x,y,w,h in boxes]
 return boxes,crops
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--min-area",type=int,default=20); a=p.parse_args(); boxes,crops=segment(a.image,a.min_area); print("Connected components:",len(crops)); print("Boxes:",boxes)
