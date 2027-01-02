"""Entry point for the mini_an4 fixture ESP2ST recipe."""

from espnet3.systems.esp2_st.system import ESP2STSystem
from espnet3.systems.launch import launch

if __name__ == "__main__":
    launch(ESP2STSystem)
