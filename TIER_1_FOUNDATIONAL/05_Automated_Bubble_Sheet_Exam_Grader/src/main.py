import argparse, cv2, numpy as np, json
def grade(path,key,grid):
 im=cv2.imread(path)
 if im is None: raise FileNotFoundError(path)
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); bw=cv2.adaptiveThreshold(cv2.GaussianBlur(gray,(5,5),0),255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,8)
 # Grid must be calibrated to the printed template: [x0,y0,cell_w,cell_h,questions,choices].
 x0,y0,cw,ch,nq,nc=grid; answers=[]; review=[]
 for q in range(nq):
  scores=[]
  for c in range(nc):
   x=x0+c*cw; y=y0+q*ch; roi=bw[y+int(.2*ch):y+int(.8*ch),x+int(.2*cw):x+int(.8*cw)]
   scores.append(float(np.count_nonzero(roi)/max(1,roi.size)))
  order=np.argsort(scores)[::-1]; chosen=int(order[0]); ambiguous=len(order)>1 and scores[order[1]]>.75*scores[order[0]]
  answers.append(chr(65+chosen) if scores[chosen]>.18 and not ambiguous else None)
  if ambiguous: review.append(q+1)
 correct=sum(a==key[i] for i,a in enumerate(answers) if i<len(key)); return answers,correct,review
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--key",required=True,help="JSON list, e.g. [\"A\",\"C\"]"); p.add_argument("--grid",required=True,help="JSON [x0,y0,cell_w,cell_h,questions,choices]"); a=p.parse_args()
 key=json.loads(a.key); grid=json.loads(a.grid); ans,score,review=grade(a.image,key,grid); print(json.dumps({"answers":ans,"score":score,"manual_review_questions":review},indent=2))
