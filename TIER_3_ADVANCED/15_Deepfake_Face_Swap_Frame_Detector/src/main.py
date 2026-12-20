import argparse, cv2
def extract_faces(video,out_dir):
 import os
 os.makedirs(out_dir,exist_ok=True); cap=cv2.VideoCapture(video); cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml"); i=0
 while True:
  ok,f=cap.read()
  if not ok: break
  if i%5==0:
   g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
   for j,(x,y,w,h) in enumerate(cascade.detectMultiScale(g,1.1,5,minSize=(60,60))):
    crop=f[y:y+h,x:x+w]; cv2.imwrite(f"{out_dir}/frame_{i:06d}_{j}.jpg",cv2.resize(crop,(224,224)))
  i+=1
 cap.release(); print("Extracted face crops to",out_dir)
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("video"); p.add_argument("--output",default="data/face_crops"); a=p.parse_args(); extract_faces(a.video,a.output)
