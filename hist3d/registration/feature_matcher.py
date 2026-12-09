import cv2
import numpy as np


class FeatureMatcher:
    def __init__(self, method="ORB", n_features=2000):
        """Feature matcher using specified detection and matching methods.
        Be careful, not working with flip, only rotation + translation.

        Args:
            method (str, optional): Feature detection method ('ORB', 'SIFT', 'SURF'). Defaults to "ORB".
            n_features (int, optional): Maximum number of features to detect. Defaults to 2000.
        """
        self.method = method.upper()
        self.n_features = n_features
        self.detector = self._build_detector()

    def _build_detector(self):
        """Build the selected feature detector

        Returns:
            cv2.detector: Feature detector object.
        """
        if self.method == "ORB":
            return cv2.ORB_create(self.n_features)

        elif self.method == "SIFT":
            return cv2.SIFT_create(self.n_features)

        elif self.method == "SURF":
            if not hasattr(cv2, "xfeatures2d"):
                raise RuntimeError("SURF requires opencv-contrib-python.")
            return cv2.xfeatures2d.SURF_create(hessianThreshold=400)

        else:
            raise ValueError(f"Unknown feature method: {self.method}")

    def detect_and_describe(self, img):
        """Detect keypoints + descriptors

        Args:
            img (np.ndarray): Input image.

        Returns:
            tuple: Tuple of (list of cv2.KeyPoint, np.ndarray of descriptors).
        """
        img = kp, des = self.detector.detectAndCompute(img, None)
        return kp, des

    def match_descriptors(self, desA, desB, ratio=0.75):
        """Descriptor matching: ORB uses Hamming, rest use FLANN

        Args:
            desA (np.ndarray): Descriptors from first image.
            desB (np.ndarray): Descriptors from second image.
            ratio (float, optional): Lowe's ratio test threshold. Defaults to 0.75.

        Returns:
            list: List of cv2.DMatch objects representing good matches.
        """
        if desA is None or desB is None:
            return []

        if self.method == "ORB":
            # Hamming distance
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            knn = bf.knnMatch(desA, desB, k=2)

        else:
            # FLANN parameters for SIFT/SURF (float descriptors)
            index_params = dict(algorithm=1, trees=5)  # KD-tree
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            knn = flann.knnMatch(desA, desB, k=2)

        # Lowe ratio test
        good = []
        for m_n in knn:
            if len(m_n) < 2:
                continue
            m, n = m_n
            if m.distance < ratio * n.distance:
                good.append(m)

        return good

    def estimate_affine(self, kpA, kpB, matches, ransac_thresh=3.0):
        """RANSAC Affine estimation

        Args:
            kpA (list): Keypoints from first image.
            kpB (list): Keypoints from second image.
            matches (list): List of cv2.DMatch objects.
            ransac_thresh (float, optional): RANSAC reprojection threshold. Defaults to 3.0.

        Returns:
            tuple: Tuple of (np.ndarray transformation matrix (2x3), np.ndarray inliers mask).
        """
        if len(matches) < 4:
            return None, None

        ptsA = np.float32([kpA[m.queryIdx].pt for m in matches])
        ptsB = np.float32([kpB[m.trainIdx].pt for m in matches])

        M, inliers = cv2.estimateAffine2D(
            ptsB.reshape(-1, 1, 2), ptsA.reshape(-1, 1, 2), method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh
        )

        return M, inliers

    def score_transform(self, kpA, kpB, matches, M, inliers):
        """Scoring function: inliers + reprojection

        Args:
            kpA (list): Keypoints from first image.
            kpB (list): Keypoints from second image.
            matches (list): List of cv2.DMatch objects.
            M (np.ndarray or None): Transformation matrix (2x3).
            inliers (np.ndarray or None): Inliers mask.

        Returns:
            float: Transformation quality score.
        """
        if M is None:
            return 0.0

        ptsA = np.float32([kpA[m.queryIdx].pt for m in matches])
        ptsB = np.float32([kpB[m.trainIdx].pt for m in matches])

        ones = np.ones((ptsB.shape[0], 1))
        hom = np.hstack([ptsB, ones])
        proj = (M @ hom.T).T

        dists = np.linalg.norm(proj - ptsA, axis=1)

        inliers_mask = inliers.ravel().astype(bool)
        if inliers_mask.sum() > 0:
            err = np.median(dists[inliers_mask])
        else:
            err = np.median(dists)

        score = inliers_mask.sum() / (1 + err)
        return score

    def match_images(self, imgA, imgB, min_matches=10):
        """Full matching pipeline between 2 images

        Args:
            imgA (np.ndarray): First image.
            imgB (np.ndarray): Second image.

        Returns:
            tuple: Tuple of (np.ndarray transformation matrix (2x3), np.ndarray inliers mask, float score).
        """
        kpA, desA = self.detect_and_describe(imgA)
        kpB, desB = self.detect_and_describe(imgB)

        matches = self.match_descriptors(desA, desB)

        if len(matches) < min_matches:
            return None, None, 0.0

        M, inliers = self.estimate_affine(kpA, kpB, matches)

        score = self.score_transform(kpA, kpB, matches, M, inliers)

        return M, inliers, score
