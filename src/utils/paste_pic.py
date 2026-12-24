import cv2, os
import numpy as np
from tqdm import tqdm
import uuid

from src.utils.videoio import save_video_with_watermark 

def paste_pic(video_path, pic_path, crop_info, new_audio_path, full_video_path, extended_crop=False):

    if not os.path.isfile(pic_path):
        raise ValueError('pic_path must be a valid path to video/image file')
    elif pic_path.split('.')[-1] in ['jpg', 'png', 'jpeg']:
        # loader for first frame
        full_img = cv2.imread(pic_path)
    else:
        # loader for videos
        video_stream = cv2.VideoCapture(pic_path)
        _, full_img = video_stream.read()
        video_stream.release()
    frame_h = full_img.shape[0]
    frame_w = full_img.shape[1]

    if len(crop_info) != 3:
        print("you didn't crop the image")
        return
    else:
        r_w, r_h = crop_info[0]
        clx, cly, crx, cry = crop_info[1]
        lx, ly, rx, ry = crop_info[2]
        lx, ly, rx, ry = int(lx), int(ly), int(rx), int(ry)
        # oy1, oy2, ox1, ox2 = cly+ly, cly+ry, clx+lx, clx+rx
        # oy1, oy2, ox1, ox2 = cly+ly, cly+ry, clx+lx, clx+rx

        if extended_crop:
            oy1, oy2, ox1, ox2 = cly, cry, clx, crx
        else:
            oy1, oy2, ox1, ox2 = cly+ly, cly+ry, clx+lx, clx+rx

    tmp_path = os.path.join(os.path.dirname(full_video_path), str(uuid.uuid4()) + '.mp4')
    capture = cv2.VideoCapture(video_path)
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_w, frame_h))
        if not capture.isOpened() or not writer.isOpened():
            raise OSError("Cannot open paste-back video")
        with tqdm(total=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), desc='seamlessClone') as progress:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                patch = cv2.resize(frame, (ox2 - ox1, oy2 - oy1))
                mask = np.full(patch.shape, 255, dtype=np.uint8)
                center = ((ox1 + ox2) // 2, (oy1 + oy2) // 2)
                writer.write(cv2.seamlessClone(patch, full_img, mask, center, cv2.NORMAL_CLONE))
                progress.update()
        writer.release()
        save_video_with_watermark(tmp_path, new_audio_path, full_video_path, watermark=False)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
