import cv2
import numpy as np
import os

points = []
drawing = True

def mouse_callback(event, x, y, flags, param):
    global points, drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point ajouté: {(x, y)}")

    elif event == cv2.EVENT_RBUTTONDOWN:
        # clic droit = terminer le polygone
        drawing = False

def create_mask(image_path):
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    global points, drawing

    image = cv2.imread(image_path)
    clone = image.copy()

    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", mouse_callback)

    print("Clique gauche = ajouter un point")
    print("Clique droit = terminer la sélection")

    while True:
        temp = clone.copy()

        # dessiner les points
        for p in points:
            cv2.circle(temp, p, 3, (0, 255, 0), -1)

        # dessiner les lignes
        if len(points) > 1:
            cv2.polylines(temp, [np.array(points)], False, (255, 0, 0), 2)

        cv2.imshow("Image", temp)

        key = cv2.waitKey(1) & 0xFF
        if not drawing:
            break
        if key == 27:  # ESC pour quitter
            break

    # =========================
    # Créer le masque
    # =========================
    mask = np.zeros(image.shape[:2], dtype=np.uint8)

    if len(points) > 2:
        pts = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

    cv2.imwrite(f"{base_name}_mask.png", mask)

    cv2.waitKey(0)
    cv2.destroyAllWindows()



if __name__ == '__main__':
    create_mask("./imgs/voilier.png")
