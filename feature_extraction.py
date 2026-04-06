# feature_extraction.py - thêm vào đầu file
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import warnings
warnings.filterwarnings('ignore')

def extract_feature_vector_simple(image):
    """
    Phiên bản SIMPLE với debug
    """
    try:
        # Debug: in kích thước ảnh đầu vào
        print(f"[DEBUG] Input image shape: {image.shape}")
        
        # Đảm bảo ảnh đã được resize
        if image.shape[0] != 224 or image.shape[1] != 224:
            image = cv2.resize(image, (224, 224))
        
        # 1. Màu sắc: HSV histogram (512 features)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        color_feat = hist.flatten()  # 512
        
        # 2. Kết cấu: LBP (26 features)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lbp = local_binary_pattern(gray, 24, 3, method='uniform')
        texture_feat, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 27))
        texture_feat = texture_feat.astype('float32')
        texture_sum = texture_feat.sum()
        if texture_sum > 0:
            texture_feat /= texture_sum
        else:
            texture_feat = np.zeros(26)
        
        # 3. Hình dạng cơ bản (5 features)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(cnt))
            perimeter = float(cv2.arcLength(cnt, True))
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w/h if h != 0 else 0
            circularity = (4 * np.pi * area) / (perimeter * perimeter) if perimeter != 0 else 0
            shape_feat = np.array([area, perimeter, aspect_ratio, circularity, float(w*h)], dtype=np.float32)
        else:
            shape_feat = np.zeros(5, dtype=np.float32)
        
        # Ghép tất cả
        feature_vector = np.concatenate([color_feat, texture_feat, shape_feat])
        
        # Chuẩn hóa về unit vector (để cosine similarity có ý nghĩa)
        norm = np.linalg.norm(feature_vector)
        if norm > 0:
            feature_vector = feature_vector / norm
        
        # Debug: in ra một vài giá trị
        print(f"[DEBUG] Feature vector shape: {feature_vector.shape}")
        print(f"[DEBUG] First 5 values: {feature_vector[:5]}")
        print(f"[DEBUG] Norm: {np.linalg.norm(feature_vector)}")
        
        return feature_vector.astype(np.float32)
    
    except Exception as e:
        print(f"[ERROR] extract_feature_vector_simple: {e}")
        import traceback
        traceback.print_exc()
        # Trả về vector ngẫu nhiên để tránh lỗi (thay vì zero)
        return np.random.randn(543).astype(np.float32)