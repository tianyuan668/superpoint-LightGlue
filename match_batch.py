from lightglue import LightGlue, SuperPoint, DISK, SIFT, ALIKED, DoGHardNet
from lightglue.utils import load_image, rbd
import cv2
from typing import List, Union
import os
# SuperPoint+LightGlue
extractor = SuperPoint(max_num_keypoints=2048).eval().cuda()  # load the extractor
matcher = LightGlue(features='superpoint').eval().cuda()  # load the matcher

def get_image_paths(directory: str, extensions: List[str] = None) -> List[str]:
    """获取目录中所有图像文件的路径"""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    image_paths = []
    for filename in os.listdir(directory):
        if any(filename.lower().endswith(ext) for ext in extensions):
            image_paths.append(os.path.join(directory, filename))
    
    print(f"在目录 {directory} 中找到 {len(image_paths)} 张图像")
    return image_paths

# # or DISK+LightGlue, ALIKED+LightGlue or SIFT+LightGlue
# extractor = DISK(max_num_keypoints=2048).eval().cuda()  # load the extractor
# matcher = LightGlue(features='disk').eval().cuda()  # load the matcher

# load each image as a torch.Tensor on GPU with shape (3,H,W), normalized in [0,1]
image1 = load_image(r'/code/017.xt/LightGlue-main/1.png').cuda()

paths = get_image_paths(r"/code/017.xt/LightGlue-main")
for path in paths:
    
    image0 = load_image(path).cuda()
    # extract local features
    feats0 = extractor.extract(image0)  # auto-resize the image, disable with resize=None
    feats1 = extractor.extract(image1)

    # match the features
    matches01 = matcher({'image0': feats0, 'image1': feats1})
    feats0, feats1, matches01 = [rbd(x) for x in [feats0, feats1, matches01]]  # remove batch dimension
    matches = matches01['matches']  # indices with shape (K,2)
    points0 = feats0['keypoints'][matches[..., 0]]  # coordinates in image #0, shape (K,2)
    points1 = feats1['keypoints'][matches[..., 1]]  # coordinates in image #1, shape (K,2)
    points0_np = points0.cpu().numpy()
    points1_np = points1.cpu().numpy()
    
    H, mask = affine_matrix, inliers = cv2.estimateAffine2D(
            points0_np[:50], points1_np[:50], method=cv2.RANSAC, ransacReprojThreshold=5.0
        )
    
    print("透视变换矩阵 H:")
    print(H)
    print("内点掩码 (inliers):", mask.sum(), "/", len(mask))

    image1_np = cv2.imread(r"/code/017.xt/LightGlue-main/1.png")
    image0_np = cv2.imread(path)
    # 使用透视变换矩阵对齐图像
    height, width = image1_np.shape[:2]
    warped_img = cv2.warpAffine(image0_np, H, (width+50, height))
    cv2.imwrite(path,warped_img)
