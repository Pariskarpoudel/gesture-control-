import cv2 as cv
import mediapipe as mp
import time 


class handDetector(): 
    def __init__(self, mode=False, maxHands=2 , detectionCon=0.5, trackCon=0.5):
        self.mode = mode  # static image mode , parameter in .Hands() to configure
        self.maxHands = maxHands 
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.results = None
        self.mpHands = mp.solutions.hands 
        # self.hands = self.mpHands.Hands(self.mode, self.maxHands, self.detectionCon, self.trackCon)
        # self.mpHands.hands doesnt support positional arguments like that , it only supports keyword arguments as shown below
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils


    def findHands(self,img, draw=True): 
        """ auta frame or img lai process garcha"""
        imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB) 
        self.results = self.hands.process(imgRGB)  # i want this in findposition func too , so made it a attribute of class rather than local variable of this method
        if self.results.multi_hand_landmarks: 
            for handlms in self.results.multi_hand_landmarks:
                if draw:
                    # we will draw the landmarks on the image itself
                    # draw nagarna ni sakinxa , yedi malai aru ni visual kaam garna xa vani , coz even if i not draw , i still get the landmark values(positions)
                    self.mpDraw.draw_landmarks(img, handlms, self.mpHands.HAND_CONNECTIONS) # coz we will be displaying bgr image , not rgb through opencv , (img,handLms) matra garepaar we would only see the landmarks without connections

        return img   


    def findPosition(self, img, handNo=0 , draw=True, landmarkNo=None):
        """ returns the list of landmarks with their positions"""   
        lmlist = [] 
        if self.results.multi_hand_landmarks: 
            myHand = self.results.multi_hand_landmarks[handNo]  
          # so we are giving landmark list for the  first hand only
            for id,lm in enumerate(myHand.landmark): 
                h,w,c = img.shape 
                cx,cy = int(lm.x * w), int(lm.y * h)  # converting the normalized coordinates to pixel coordinates
                lmlist.append([id,cx,cy])
                if draw:
                    if landmarkNo is not None and id == landmarkNo:
                        # lets return all the landmarks list , but draw only on the asked landmark
                        cv.circle(img, (cx,cy), 15, (255,0,255), cv.FILLED) 

        return lmlist





def main():
    # testing the class
    pTime = 0
    cTime = 0 
    cap = cv.VideoCapture(0)
    detector = handDetector()  # create an instance of the class 

    while True: 
        success ,  img = cap.read()
        img = detector.findHands(img) 
        lmlist = detector.findPosition(img, landmarkNo=4)  # 4 is the index of thumb tip landmark
        # i can call all params as positional , all as keywords , in mix : (positional first, keyword later): func(1, 2, arg3=3) ✅ func(arg1=1, 2, 3) ❌
        # lmlist ta list of all landmarks ho , 4 index wala landmark lai ta maile herna khojya matra ho
        if len(lmlist) != 0: 
            print(lmlist[4])   # tip of thumb 
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime  #  next pali ko lagi

        cv.putText(img, str(int(fps)), (10, 70), cv.FONT_HERSHEY_PLAIN, 3,
                (255, 0, 255), 3)


        
        cv.imshow("Image", img)

        if cv.waitKey(1) & 0xFF == 27:  # 27 = ESC key , # waits for a keypress for 1 ms (for each frame), if not pressed, it moves on , mostly used in loops 
            break

    cap.release()               
    cv.destroyAllWindows() 



if __name__ == "__main__":
    main()