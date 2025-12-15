from torch.utils.data import DataLoader
from utils import *
from network.Network import *
from tqdm import tqdm
from tensorboardX import SummaryWriter

from utils.load_train_setting import *

'''
train
'''

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Use enhanced loss based on configuration
network = Network(H, W, message_length, noise_layers, device, batch_size, lr, with_diffusion, only_decoder, use_enhanced_loss=use_enhanced_loss)

# Add learning rate scheduler
scheduler_ed = torch.optim.lr_scheduler.ReduceLROnPlateau(
    network.opt_encoder_decoder, mode='min', factor=0.5, patience=5, verbose=True
)
scheduler_d = torch.optim.lr_scheduler.ReduceLROnPlateau(
    network.opt_discriminator, mode='min', factor=0.5, patience=5, verbose=True
	)

train_dataset = MBRSDataset(os.path.join(dataset_path, "train"), H, W, nums = 1000 )
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)

val_dataset = MBRSDataset(os.path.join(dataset_path, "val"), H, W, nums = 200 )
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

if train_continue:
	EC_path = "results/" + train_continue_path + "/models/EC_" + str(train_continue_epoch) + ".pth"
	D_path = "results/" + train_continue_path + "/models/D_" + str(train_continue_epoch) + ".pth"
	network.load_model(EC_path, D_path)

# Initialize TensorBoard writer
writer = SummaryWriter(log_dir=result_folder + "tensorboard/")

print("\nStart training : \n\n")

for epoch in range(epoch_number):

	epoch += train_continue_epoch if train_continue else 0

	running_result = {
		"error_rate": 0.0,
		"psnr": 0.0,
		"ssim": 0.0,
		"g_loss": 0.0,
		"g_loss_on_discriminator": 0.0,
		"g_loss_on_encoder": 0.0,
		"g_loss_on_decoder": 0.0,
		"d_cover_loss": 0.0,
		"d_encoded_loss": 0.0
	}

	start_time = time.time()

	'''
	train
	'''
	num = 0
	train_pbar = tqdm(train_dataloader, desc=f"Epoch {epoch} [Train]", leave=True)
	for _, images, in enumerate(train_pbar):
		image = images.to(device)
		message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], message_length))).to(device)

		result = network.train(image, message) if not only_decoder else network.train_only_decoder(image, message)

		for key in result:
			running_result[key] += float(result[key])

		num += 1

		# Update adaptive loss weights if using enhanced loss
		if hasattr(network, 'adaptive_weights'):
			network.adaptive_weights.update(result, epoch)

		# Update progress bar with current metrics
		train_pbar.set_postfix({
			"err": f"{running_result['error_rate']/num:.4f}",
			"psnr": f"{running_result['psnr']/num:.2f}",
			"ssim": f"{running_result['ssim']/num:.4f}",
			"g_loss": f"{running_result['g_loss']/num:.4f}"
		})

	'''
	train results
	'''
	train_time = int(time.time() - start_time)
	content = "Epoch " + str(epoch) + " : " + str(train_time) + "s\n"
	for key in running_result:
		avg_value = running_result[key] / num
		content += key + "=" + str(avg_value) + ","
		# Log to TensorBoard
		writer.add_scalar(f"train/{key}", avg_value, epoch)
	content += "\n"

	with open(result_folder + "/train_log.txt", "a") as file:
		file.write(content)
	print(content)

	'''
	validation
	'''

	val_result = {
		"error_rate": 0.0,
		"psnr": 0.0,
		"ssim": 0.0,
		"g_loss": 0.0,
		"g_loss_on_discriminator": 0.0,
		"g_loss_on_encoder": 0.0,
		"g_loss_on_decoder": 0.0,
		"d_cover_loss": 0.0,
		"d_encoded_loss": 0.0
	}

	start_time = time.time()

	saved_iterations = np.random.choice(np.arange(len(val_dataloader)), size=save_images_number, replace=False)
	saved_all = None

	num = 0
	val_pbar = tqdm(val_dataloader, desc=f"Epoch {epoch} [Val]", leave=True)
	for i, images in enumerate(val_pbar):
		image = images.to(device)
		message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], message_length))).to(device)

		result, (images, encoded_images, noised_images, messages, decoded_messages) = network.validation(image, message)

		for key in result:
			val_result[key] += float(result[key])

		num += 1

		# Update progress bar with current metrics
		val_pbar.set_postfix({
			"err": f"{val_result['error_rate']/num:.4f}",
			"psnr": f"{val_result['psnr']/num:.2f}",
			"ssim": f"{val_result['ssim']/num:.4f}"
		})

		if i in saved_iterations:
			if saved_all is None:
				saved_all = get_random_images(image, encoded_images, noised_images)
			else:
				saved_all = concatenate_images(saved_all, image, encoded_images, noised_images)

	save_images(saved_all, epoch, result_folder + "images/", resize_to=(W, H))

	'''
	validation results
	'''
	val_time = int(time.time() - start_time)
	content = "Epoch " + str(epoch) + " : " + str(val_time) + "s\n"
	for key in val_result:
		avg_value = val_result[key] / num
		content += key + "=" + str(avg_value) + ","
		# Log to TensorBoard
		writer.add_scalar(f"val/{key}", avg_value, epoch)
	content += "\n"

	with open(result_folder + "/val_log.txt", "a") as file:
		file.write(content)
	print(content)

	# Update learning rate schedulers
	avg_val_loss = val_result['g_loss'] / num
	scheduler_ed.step(avg_val_loss)
	scheduler_d.step(avg_val_loss)

	'''
	save model
	'''
	path_model = result_folder + "models/"
	path_encoder_decoder = path_model + "EC_" + str(epoch) + ".pth"
	path_discriminator = path_model + "D_" + str(epoch) + ".pth"
	network.save_model(path_encoder_decoder, path_discriminator)

# Close TensorBoard writer
writer.close()
