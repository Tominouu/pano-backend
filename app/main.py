from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
import numpy as np
import cv2
import io

app = FastAPI()

def read_imagefile(file: UploadFile) -> np.ndarray:
    data = file.file.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

@app.post("/stitch")
async def stitch_endpoint(files: list[UploadFile] = File(...)):
    if len(files) < 2:
        raise HTTPException(status_code=400, detail="Upload at least 2 images")
    
    imgs = []
    for f in files:
        img = read_imagefile(f)
        if img is None:
            raise HTTPException(status_code=400, detail=f"Invalid image: {f.filename}")
        imgs.append(img)

    try:
        stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    except AttributeError:
        stitcher = cv2.createStitcher(False)

    status, pano = stitcher.stitch(imgs)
    if status != cv2.Stitcher_OK and status != 0:
        raise HTTPException(status_code=500, detail=f"Stitching failed (code {status})")

    is_success, buffer = cv2.imencode('.jpg', pano, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not is_success:
        raise HTTPException(status_code=500, detail="Failed to encode image")
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")
