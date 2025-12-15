from . import Identity
import torch.nn as nn
from . import get_random_int


class Combined(nn.Module):

	def __init__(self, list=None):
		super(Combined, self).__init__()
		if list is None:
			list = [Identity()]
		self.list = list

	def forward(self, image_and_cover):
		id = get_random_int([0, len(self.list) - 1])
		return self.list[id](image_and_cover)


# Joint attck 
class JointAttack(nn.Module):
	def __init__(self, list = None ):
		super(JointAttack, self).__init__()
		if list is None:
			list = [Identity()]	
		self.list = list 
	def forward(self, image_and_cover ):
		# do the attack sequentiall
		cover_image , host_image = image_and_cover 

		for layer in self.list:
			cover_image = layer([cover_image, host_image])
		return cover_image 