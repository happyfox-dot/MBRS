'''
class to load settings config

By jzyustc, 2020/12/16
Updated to support YAML config with OmegaConf

'''
from omegaconf import OmegaConf


class YamlConfig:

	def __init__(self, ):
		self.__config__ = None

	def load_yaml_file(self, path: str):
		self.__config__ = OmegaConf.load(path)
		self.set_items()

	def load_yaml(self, data: dict):
		self.__config__ = OmegaConf.create(data)
		self.set_items()

	def set_items(self):
		for key in self.__config__:
			value = self.__config__[key]
			# Convert OmegaConf containers to native Python types
			if OmegaConf.is_list(value):
				value = OmegaConf.to_container(value, resolve=True)
			elif OmegaConf.is_dict(value):
				value = OmegaConf.to_container(value, resolve=True)
			self.__setattr__(key, value)

	def get_items(self):
		items = []
		for key in self.__config__:
			items.append((key, self.__config__[key]))
		return items
