# 21703_-_OpenCV-
# AR 3D Hand Gesture Interaction

基於 OpenCV、cvzone 與 MediaPipe 開發的非接觸式 3D 手勢互動系統。

## 環境需求與安裝
```bash
pip install opencv-python cvzone mediapipe numpy
單食指：點擊上方 3D 圖示生成物件、選取與拖曳移動

握拳：放下並鎖定物件 / 取消選取

雙手單食指：縮放物件大小

單食指 + 副手三指：3D 空間旋轉物件

快捷鍵 F：切換 Debug 模式（顯示/隱藏手部骨架、頂點與狀態列）

快捷鍵 I：長按顯示手勢操作示意面板

快捷鍵 Q：結束程式
