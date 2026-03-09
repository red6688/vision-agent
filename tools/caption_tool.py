from vlm.inference import VLMInference

class CaptionTool:
    def __init__(self, inference_engine: VLMInference):
        self.inference_engine = inference_engine
        self.description = "Generate a caption for an image. Input: image_path. Output: caption text."

    def execute(self, image_path):
        prompt = "Describe this image in detail."
        return self.inference_engine.generate(image_path, prompt)
