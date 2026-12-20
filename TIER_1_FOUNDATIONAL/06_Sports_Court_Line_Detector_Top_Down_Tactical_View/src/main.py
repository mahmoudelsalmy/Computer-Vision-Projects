import argparse, cv2, numpy as np, json
def topdown(image,src_points,width=800,height=500):
 src=np.float32(src_points); dst=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
 H=cv2.getPerspectiveTransform(src,dst); return cv2.warpPerspective(image,H,(width,height))
def line_map(image):
 g=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); e=cv2.Canny(cv2.GaussianBlur(g,(5,5),0),50,150)
 lines=cv2.HoughLinesP(e,1,np.pi/180,70,minLineLength=60,maxLineGap=15); out=image.copy()
 if lines is not None:
  for x1,y1,x2,y2 in lines[:,0]: cv2.line(out,(x1,y1),(x2,y2),(0,255,0),2)
 return out
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--corners",required=True,help="JSON [[x,y],...] in TL,TR,BR,BL order"); p.add_argument("-o","--output",default="data/output/topdown.jpg"); a=p.parse_args()
 im=cv2.imread(a.image); cv2.imwrite(a.output,topdown(im,json.loads(a.corners))); print("Saved",a.output)
