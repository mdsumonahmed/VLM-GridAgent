from Env.GridWorldEnv import GridWorldEnv
from agent.vlm_agent import SimulatedVLM, text_to_action
from PIL import Image
import numpy as np

def main():
    formula = ("(F gem) & (F door)", 5, "pickaxe-gem-door")

    env = GridWorldEnv(formula=formula, render_mode="rgb_array")
    agent = SimulatedVLM()

    # Reset
    obs, reward, info = env.reset()

    for step in range(50):

        # Render RGB frame
        rgb = env.render()
        obs_img = Image.fromarray(rgb)

        instruction = "Go collect the gem and exit the door."

        # VLM → action text
        action_text = agent.query(obs_img, instruction)
        action = text_to_action(action_text)

        # Step environment (supports both 4-tuple and 5-tuple)
        step_result = env.step(action)

        if len(step_result) == 5:
            obs, reward, terminated, truncated, info = step_result
            done = terminated or truncated
        elif len(step_result) == 4:
            obs, reward, done, info = step_result
        else:
            raise ValueError("Unsupported step() return format:", step_result)

        print(f"Step={step}, Action={action_text}, Reward={reward}, Info={info}")

        if done:
            break

    print("Episode finished.")

if __name__ == "__main__":
    main()
