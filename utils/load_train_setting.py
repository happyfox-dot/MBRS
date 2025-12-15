from .settings import *
import os
import time
import argparse

'''
parse arguments
'''
parser = argparse.ArgumentParser(description='MBRS Training')
parser.add_argument('--config', type=str, default='train_settings.yaml', help='Path to the training config file')
args = parser.parse_args()

'''
params setting
'''
settings = YamlConfig()
settings.load_yaml_file(args.config)

with_diffusion = settings.with_diffusion
only_decoder = settings.only_decoder

project_name = settings.project_name
dataset_path = settings.dataset_path
epoch_number = settings.epoch_number
batch_size = settings.batch_size
train_continue = settings.train_continue
train_continue_path = settings.train_continue_path
train_continue_epoch = settings.train_continue_epoch
save_images_number = settings.save_images_number
lr = settings.lr  # OmegaConf automatically handles type conversion
H, W, message_length = settings.H, settings.W, settings.message_length,
noise_layers = list(settings.noise_layers)  # Convert to native Python list
use_enhanced_loss = getattr(settings, 'use_enhanced_loss', True)  # Default to True if not specified

'''
file preparing
'''
full_project_name = project_name + "_m" + str(message_length)
for noise in noise_layers:
	full_project_name += "_" + noise
result_folder = "results/" + time.strftime(full_project_name + "__%Y_%m_%d__%H_%M_%S", time.localtime()) + "/"
if not os.path.exists(result_folder): os.mkdir(result_folder)
if not os.path.exists(result_folder + "images/"): os.mkdir(result_folder + "images/")
if not os.path.exists(result_folder + "models/"): os.mkdir(result_folder + "models/")
with open(result_folder + "/train_params.txt", "w") as file:
	content = "-----------------------" + time.strftime("Date: %Y/%m/%d %H:%M:%S",
														time.localtime()) + "-----------------------\n"

	for item in settings.get_items():
		content += item[0] + " = " + str(item[1]) + "\n"

	print(content)
	file.write(content)
with open(result_folder + "/train_log.txt", "w") as file:
	content = "-----------------------" + time.strftime("Date: %Y/%m/%d %H:%M:%S",
														time.localtime()) + "-----------------------\n"
	file.write(content)
with open(result_folder + "/val_log.txt", "w") as file:
	content = "-----------------------" + time.strftime("Date: %Y/%m/%d %H:%M:%S",
														time.localtime()) + "-----------------------\n"
	file.write(content)
