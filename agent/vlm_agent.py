# vlm_agent.py
import base64
import io
from PIL import Image
import numpy as np

def text_to_action(text):
    t = text.strip().lower()
    if t.startswith("up"): return 2
    if t.startswith("down"): return 0
    if t.startswith("left"): return 3
    if t.startswith("right"): return 1
    # fallback: random
    return np.random.randint(0,4)

class VLMInterface:
    """
    Replace `query()` with a real model call (OpenAI / local LLM+vision / HuggingFace).
    It must return a single word among: up, down, left, right
    """
    def query(self, image_pil, instruction):
        raise NotImplementedError("Plug a real VLM here")

class SimulatedVLM(VLMInterface):
    """
    Simple offline 'VLM' for testing:
    - Reads the image and (assuming your GridWorld renders objects at fixed positions)
      tries to locate the gem/door using naive color heuristics or by using the agent location
      encoded into the image (if you prefer). For robustness we use a fallback random action.
    NOTE: This simulated VLM assumes your GridWorld uses distinct colors for gem/door/lava/pickaxe.
    """
    def __init__(self, debug=False):
        self.debug = debug

    def query(self, image_pil, instruction):
        # Convert PIL->numpy
        img = np.array(image_pil.convert("RGB"))
        h, w, _ = img.shape

        # Very naive: check where the gem image-color appears.
        # Choose pixel colors to detect: adjust these to match your sprite palette.
        # Here we simply split image into grid cells and return direction towards gem center.
        grid_size = 4  # assume 4x4 grid
        cell_h = h // grid_size
        cell_w = w // grid_size

        # compute "energy" per cell (bright pixels)
        cell_scores = np.zeros((grid_size, grid_size))
        for r in range(grid_size):
            for c in range(grid_size):
                cell = img[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
                # score by non-white pixels presence (something in the cell)
                score = np.sum(1 - (cell.mean(axis=2) / 255.0))  # larger if darker/colored
                cell_scores[r,c] = score

        # find the highest-scoring cell (assume object of interest)
        target_r, target_c = np.unravel_index(np.argmax(cell_scores), cell_scores.shape)

        # find agent: we assume agent is top-left (or detect lowest-scoring/empty cell)
        # Fallback: search for the cell with smallest score and treat it as agent (weak heuristic)
        agent_r, agent_c = np.unravel_index(np.argmin(cell_scores), cell_scores.shape)

        dr = target_r - agent_r
        dc = target_c - agent_c

        if self.debug:
            print("agent:", (agent_r,agent_c), "target:", (target_r,target_c), "dr,dc:", (dr,dc))

        # If instruction contains "gem" then go towards target cell.
        # Choose major axis
        if abs(dr) >= abs(dc):
            if dr < 0:
                return "up"
            elif dr > 0:
                return "down"
        else:
            if dc < 0:
                return "left"
            elif dc > 0:
                return "right"

        # If already on same cell, random move
        return np.random.choice(["up","down","left","right"])
