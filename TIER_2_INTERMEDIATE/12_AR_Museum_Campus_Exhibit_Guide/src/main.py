import argparse, cv2, numpy as np
def overlay(frame,marker_length=0.05):
 aruco=cv2.aruco; dictionary=aruco.getPredefinedDictionary(aruco.DICT_4X4_50); params=aruco.DetectorParameters()
 corners,ids,_=aruco.ArucoDetector(dictionary,params).detectMarkers(frame)
 if ids is not None:
  aruco.drawDetectedMarkers(frame,corners,ids)
  cv2.putText(frame,f"Exhibit marker {int(ids[0][0])}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
 return frame,ids
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("video"); p.add_argument("--output",default="data/output/ar_demo.mp4"); a=p.parse_args(); cap=cv2.VideoCapture(a.video); writer=None
 while True:
  ok,f=cap.read()
  if not ok: break
  f,_=overlay(f)
  if writer is None: writer=cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*"mp4v"),cap.get(5) or 25,(f.shape[1],f.shape[0]))
  writer.write(f)
 if writer: writer.release()
 cap.release(); print("Saved",a.output)
