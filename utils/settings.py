'''
class to load settings config

By jzyustc, 2020/12/16
Updated to support YAML config

'''
import yaml


class YamlConfig:

	def __init__(self, ):
		self.__yaml__ = None

	def load_yaml_file(self, path: str):
		with open(path, "r") as file:
			self.__yaml__ = yaml.safe_load(file)
			file.close()

		self.set_items()

	def load_yaml(self, data: dict):
		self.__yaml__ = data

		self.set_items()

	def set_items(self):

		for key in self.__yaml__:
			self.__setattr__(key, self.__yaml__[key])

	def get_items(self):
		items = []
		for key in self.__yaml__:
			items.append((key, self.__yaml__[key]))
		return items
