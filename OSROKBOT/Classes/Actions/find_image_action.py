from Actions.action import Action
from image_finder import ImageFinder
from window_handler import WindowHandler
import time

class FindImageAction(Action):
    def __init__(self, image: str, count: int = 1, delay=0.1, retard=0):
        self.image_finder = ImageFinder()
        self.image = image
        self.window_handler = WindowHandler()
        self.window_title = 'Rise of Kingdoms'
        self.delay = delay
        self.retard = retard
        self.count = count  # Number of times the image must be found

    def execute(self):
        screenshot, win = self.window_handler.screenshot_window(self.window_title)
        return self.image_finder.find_image(self.image, screenshot, win, min_matches=self.count)
