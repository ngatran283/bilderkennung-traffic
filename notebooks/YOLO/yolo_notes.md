# YOLO Readme

(-> Go to Model Training Description)[#Model]

## Dataset

### Data Structure

```
    FullIJCNN2013/
                |                       
                +- 00/          ⌉
                +- (...)/       >  Cropped Images of signs; dir name = class, filename = image id
                +- 42/          ⌋
                |                       
                +- 00000.ppm    ⌉
                + (...)         >  All 900 Images (including ones with multiple signs)
                +- 00899.ppm    ⌋
                |                      
                +- gt.txt       > Ground truth file (path, x1, y1, x2, y2, class)

```

### Classes

| Image | Class | Name | Category |
|:---:| :---: | :--- | :---|
| ![image](../../data/processed/Meta/0.png) | 0 |  speed limit 20  | prohibitory |
| ![image](../../data/processed/Meta/1.png) | 1 |  speed limit 30  | prohibitory |
| ![image](../../data/processed/Meta/2.png) | 2 |  speed limit 50  | prohibitory |
| ![image](../../data/processed/Meta/3.png) | 3 |  speed limit 60  | prohibitory |
| ![image](../../data/processed/Meta/4.png) | 4 |  speed limit 70  | prohibitory |
| ![image](../../data/processed/Meta/5.png) | 5 |  speed limit 80  | prohibitory |
| ![image](../../data/processed/Meta/6.png) | 6 |  restriction ends 80  | other |
| ![image](../../data/processed/Meta/7.png) | 7 |  speed limit 100  | prohibitory |
| ![image](../../data/processed/Meta/8.png) | 8 |  speed limit 120  | prohibitory |
| ![image](../../data/processed/Meta/9.png) | 9 |  no overtaking  | prohibitory |
| ![image](../../data/processed/Meta/10.png) | 10 |  no overtaking (trucks)  | prohibitory |
| ![image](../../data/processed/Meta/11.png) | 11 |  priority at next intersection  | danger |
| ![image](../../data/processed/Meta/12.png) | 12 |  priority road  | other |
| ![image](../../data/processed/Meta/13.png) | 13 |  give way  | other |
| ![image](../../data/processed/Meta/14.png) | 14 |  stop  | other |
| ![image](../../data/processed/Meta/15.png) | 15 |  no traffic both ways  | prohibitory |
| ![image](../../data/processed/Meta/16.png) | 16 |  no trucks  | prohibitory |
| ![image](../../data/processed/Meta/17.png) | 17 |  no entry  | other |
| ![image](../../data/processed/Meta/18.png) | 18 |  danger  | danger |
| ![image](../../data/processed/Meta/19.png) | 19 |  bend left  | danger |
| ![image](../../data/processed/Meta/20.png) | 20 |  bend right  | danger |
| ![image](../../data/processed/Meta/21.png) | 21 |  bend  | danger |
| ![image](../../data/processed/Meta/22.png) | 22 |  uneven road  | danger |
| ![image](../../data/processed/Meta/23.png) | 23 |  slippery road  | danger |
| ![image](../../data/processed/Meta/24.png) | 24 |  road narrows  | danger |
| ![image](../../data/processed/Meta/25.png) | 25 |  construction  | danger |
| ![image](../../data/processed/Meta/26.png) | 26 |  traffic signal  | danger |
| ![image](../../data/processed/Meta/27.png) | 27 |  pedestrian crossing  | danger |
| ![image](../../data/processed/Meta/28.png) | 28 |  school crossing  | danger |
| ![image](../../data/processed/Meta/29.png) | 29 |  cycles crossing  | danger |
| ![image](../../data/processed/Meta/30.png) | 30 |  snow  | danger |
| ![image](../../data/processed/Meta/31.png) | 31 |  animals  | danger |
| ![image](../../data/processed/Meta/32.png) | 32 |  restriction ends  | other |
| ![image](../../data/processed/Meta/33.png) | 33 |  go right  | mandatory |
| ![image](../../data/processed/Meta/34.png) | 34 |  go left  | mandatory |
| ![image](../../data/processed/Meta/35.png) | 35 |  go straight  | mandatory |
| ![image](../../data/processed/Meta/36.png) | 36 |  go right or straight  | mandatory |
| ![image](../../data/processed/Meta/37.png) | 37 |  go left or straight  | mandatory |
| ![image](../../data/processed/Meta/38.png) | 38 |  keep right  | mandatory |
| ![image](../../data/processed/Meta/39.png) | 39 |  keep left  | mandatory |
| ![image](../../data/processed/Meta/40.png) | 40 |  roundabout  | mandatory |
| ![image](../../data/processed/Meta/41.png) | 41 |  restriction ends (overtaking)  | other |
| ![image](../../data/processed/Meta/42.png) | 42 |  restriction ends (overtaking (trucks))  | other |

___
## Model

### Current Parameters  

- 100 Epoch Training    

![confusionmatrix](img/confusion_matrix.svg)

![confusionmatrix_normalised](img/confusion_matrix_normalized.svg)

### Further Notes  

![trainingStats](img/results.svg)

- Nach 100 Epochen lässt die Lernrate nach. Modellqualität mit Precision und Accuracy ~95% und Fitness >80% gewählt.  
- (Manuelle Auswertung): Ca. 75% Confidence Threshold sollte zu gewünschten Ergebnissen führen  

___