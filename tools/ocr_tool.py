import logging
import os

class OCRTool:
    def __init__(self):
        self.description = "Extract text from an image. Input: image_path. Output: text content."
        self.ocr = None
        self._try_init_ocr()

    def _try_init_ocr(self):
        try:
            from paddleocr import PaddleOCR
            # Initialize PaddleOCR
            # use_angle_cls=True: Enable angle classification
            # lang='ch': Support Chinese and English (standard model)
            # show_log=False: Suppress verbose logging
            self.ocr = PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)
            print("PaddleOCR initialized successfully.")
        except ImportError:
            print("PaddleOCR not found. Please install via `pip install paddlepaddle paddleocr`.")
        except Exception as e:
            print(f"Failed to initialize PaddleOCR: {e}")

    def execute(self, image_path):
        if self.ocr is None:
            # Try initializing again in case it was installed after startup
            self._try_init_ocr()
            if self.ocr is None:
                return "Error: OCR tool is not available. Please ensure paddlepaddle and paddleocr are installed."

        try:
            # Run OCR
            # result structure: [ [ [box], [text, score] ], ... ]
            result = self.ocr.ocr(image_path, cls=True)
            
            if not result or result[0] is None:
                return "No text detected in the image."
            
            # Extract text content
            detected_texts = []
            for line in result[0]:
                text = line[1][0]
                detected_texts.append(text)
            
            return "\n".join(detected_texts)
            
        except Exception as e:
            return f"Error executing OCR: {str(e)}"
