from .Encoder_MP_Decoder import *
from .Discriminator import Discriminator
from .losses import CombinedLoss, AdaptiveLossWeights


class Network:

	def __init__(self, H, W, message_length, noise_layers, device, batch_size, lr, with_diffusion=False,
				 only_decoder=False, use_enhanced_loss=True):
		# device
		self.device = device
		self.use_enhanced_loss = use_enhanced_loss

		# network
		if not with_diffusion:
			self.encoder_decoder = EncoderDecoder(H, W, message_length, noise_layers).to(device)
		else:
			self.encoder_decoder = EncoderDecoder_Diffusion(H, W, message_length, noise_layers).to(device)

		self.discriminator = Discriminator().to(device)

		self.encoder_decoder = torch.nn.DataParallel(self.encoder_decoder)
		self.discriminator = torch.nn.DataParallel(self.discriminator)

		if only_decoder:
			for p in self.encoder_decoder.module.encoder.parameters():
				p.requires_grad = False

		# mark "cover" as 1, "encoded" as 0
		self.label_cover = torch.full((batch_size, 1), 1, dtype=torch.float, device=device)
		self.label_encoded = torch.full((batch_size, 1), 0, dtype=torch.float, device=device)

		# optimizer
		print(lr)
		self.opt_encoder_decoder = torch.optim.Adam(
			filter(lambda p: p.requires_grad, self.encoder_decoder.parameters()), lr=lr)
		self.opt_discriminator = torch.optim.Adam(self.discriminator.parameters(), lr=lr)

		# Enhanced loss functions
		if use_enhanced_loss:
			# Enable all loss components for better invisibility
			self.combined_loss = CombinedLoss(
				device, 
				use_perceptual=True, 
				use_ssim=True,
				use_edge=True,  # Edge-preserving loss
				use_freq=False  # Frequency loss (can be enabled if needed)
			)
			# Adjust weights to emphasize visual quality
			self.adaptive_weights = AdaptiveLossWeights({
				'discriminator': 0.0001,  # Keep discriminator weight low
				'encoder': 2.0,  # Increased encoder weight for better invisibility
				'decoder': 10.0  # Keep decoder weight high for accuracy
			})
		else:
			# Original loss functions
			self.criterion_BCE = nn.BCEWithLogitsLoss().to(device)
			self.criterion_MSE = nn.MSELoss().to(device)

		# weight of encoder-decoder loss (used if not using enhanced loss)
		self.discriminator_weight = 0.0001
		self.encoder_weight = 1
		self.decoder_weight = 10

	def train(self, images: torch.Tensor, messages: torch.Tensor):
		self.encoder_decoder.train()
		self.discriminator.train()

		with torch.enable_grad():
			# use device to compute
			images, messages = images.to(self.device), messages.to(self.device)
			encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)

			'''
			train discriminator
			'''
			self.opt_discriminator.zero_grad()

			# RAW : target label for image should be "cover"(1)
			d_label_cover = self.discriminator(images)
			if self.use_enhanced_loss:
				d_cover_loss = self.combined_loss.bce_loss(d_label_cover, self.label_cover[:d_label_cover.shape[0]])
			else:
				d_cover_loss = self.criterion_BCE(d_label_cover, self.label_cover[:d_label_cover.shape[0]])
			d_cover_loss.backward()

			# GAN : target label for encoded image should be "encoded"(0)
			d_label_encoded = self.discriminator(encoded_images.detach())
			if self.use_enhanced_loss:
				d_encoded_loss = self.combined_loss.bce_loss(d_label_encoded, self.label_encoded[:d_label_encoded.shape[0]])
			else:
				d_encoded_loss = self.criterion_BCE(d_label_encoded, self.label_encoded[:d_label_encoded.shape[0]])
			d_encoded_loss.backward()
			# Gradient clipping for stability
			torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1.0)
			self.opt_discriminator.step()

			'''
			train encoder and decoder
			'''
			self.opt_encoder_decoder.zero_grad()

			# GAN : target label for encoded image should be "cover"(0)
			g_label_decoded = self.discriminator(encoded_images)
			if self.use_enhanced_loss:
				g_loss_on_discriminator = self.combined_loss.bce_loss(g_label_decoded, self.label_cover[:g_label_decoded.shape[0]])
			else:
				g_loss_on_discriminator = self.criterion_BCE(g_label_decoded, self.label_cover[:g_label_decoded.shape[0]])

			# RAW : the encoded image should be similar to cover image
			if self.use_enhanced_loss:
				g_loss_on_encoder = self.combined_loss.encoder_loss(encoded_images, images)
			else:
				g_loss_on_encoder = self.criterion_MSE(encoded_images, images)

			# RESULT : the decoded message should be similar to the raw message
			if self.use_enhanced_loss:
				g_loss_on_decoder = self.combined_loss.decoder_loss(decoded_messages, messages)
			else:
				g_loss_on_decoder = self.criterion_MSE(decoded_messages, messages)

			# full loss with adaptive weights
			if self.use_enhanced_loss:
				weights = self.adaptive_weights.get_weights()
				g_loss = weights['discriminator'] * g_loss_on_discriminator + \
						 weights['encoder'] * g_loss_on_encoder + \
						 weights['decoder'] * g_loss_on_decoder
			else:
				g_loss = self.discriminator_weight * g_loss_on_discriminator + self.encoder_weight * g_loss_on_encoder + \
						 self.decoder_weight * g_loss_on_decoder

			g_loss.backward()
			# Gradient clipping for stability
			torch.nn.utils.clip_grad_norm_(self.encoder_decoder.parameters(), max_norm=1.0)
			self.opt_encoder_decoder.step()

			# psnr
			# psnr = kornia.losses.psnr_loss(encoded_images.detach(), images, 2)

			# ssim
			# ssim = 1 - 2 * kornia.losses.ssim(encoded_images.detach(), images, window_size=5, reduction="mean")
			psnr = kornia.metrics.psnr(encoded_images.detach(), images, 2).mean().item()

			ssim = kornia.metrics.ssim(encoded_images.detach(), images, window_size=5).mean().item()

		'''
		decoded message error rate
		'''
		error_rate = self.decoded_message_error_rate_batch(messages, decoded_messages)

		result = {
			"error_rate": error_rate,
			"psnr": psnr,
			"ssim": ssim,
			"g_loss": g_loss,
			"g_loss_on_discriminator": g_loss_on_discriminator,
			"g_loss_on_encoder": g_loss_on_encoder,
			"g_loss_on_decoder": g_loss_on_decoder,
			"d_cover_loss": d_cover_loss,
			"d_encoded_loss": d_encoded_loss
		}
		return result

	def train_only_decoder(self, images: torch.Tensor, messages: torch.Tensor):
		self.encoder_decoder.train()

		with torch.enable_grad():
			# use device to compute
			images, messages = images.to(self.device), messages.to(self.device)
			encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)

			'''
			train encoder and decoder
			'''
			self.opt_encoder_decoder.zero_grad()

			# RESULT : the decoded message should be similar to the raw message
			if self.use_enhanced_loss:
				g_loss = self.combined_loss.decoder_loss(decoded_messages, messages)
			else:
				g_loss = self.criterion_MSE(decoded_messages, messages)

			g_loss.backward()
			self.opt_encoder_decoder.step()

			# psnr
			# psnr = kornia.losses.psnr_loss(encoded_images.detach(), images, 2)

			# # ssim
			# ssim = 1 - 2 * kornia.losses.ssim(encoded_images.detach(), images, window_size=5, reduction="mean")
			psnr = kornia.metrics.psnr(encoded_images.detach(), images, 2).mean().item()

			ssim = kornia.metrics.ssim(encoded_images.detach(), images, window_size=5).mean().item()
		'''
		decoded message error rate
		'''
		error_rate = self.decoded_message_error_rate_batch(messages, decoded_messages)

		result = {
			"error_rate": error_rate,
			"psnr": psnr,
			"ssim": ssim,
			"g_loss": g_loss,
			"g_loss_on_discriminator": 0.,
			"g_loss_on_encoder": 0.,
			"g_loss_on_decoder": 0.,
			"d_cover_loss": 0.,
			"d_encoded_loss": 0.
		}
		return result

	def validation(self, images: torch.Tensor, messages: torch.Tensor):
		self.encoder_decoder.eval()
		self.discriminator.eval()

		with torch.no_grad():
			# use device to compute
			images, messages = images.to(self.device), messages.to(self.device)
			encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)

			'''
			validate discriminator
			'''
			# RAW : target label for image should be "cover"(1)
			d_label_cover = self.discriminator(images)
			if self.use_enhanced_loss:
				d_cover_loss = self.combined_loss.bce_loss(d_label_cover, self.label_cover[:d_label_cover.shape[0]])
			else:
				d_cover_loss = self.criterion_BCE(d_label_cover, self.label_cover[:d_label_cover.shape[0]])

			# GAN : target label for encoded image should be "encoded"(0)
			d_label_encoded = self.discriminator(encoded_images.detach())
			if self.use_enhanced_loss:
				d_encoded_loss = self.combined_loss.bce_loss(d_label_encoded, self.label_encoded[:d_label_encoded.shape[0]])
			else:
				d_encoded_loss = self.criterion_BCE(d_label_encoded, self.label_encoded[:d_label_encoded.shape[0]])

			'''
			validate encoder and decoder
			'''

			# GAN : target label for encoded image should be "cover"(0)
			g_label_decoded = self.discriminator(encoded_images)
			if self.use_enhanced_loss:
				g_loss_on_discriminator = self.combined_loss.bce_loss(g_label_decoded, self.label_cover[:g_label_decoded.shape[0]])
			else:
				g_loss_on_discriminator = self.criterion_BCE(g_label_decoded, self.label_cover[:g_label_decoded.shape[0]])

			# RAW : the encoded image should be similar to cover image
			if self.use_enhanced_loss:
				g_loss_on_encoder = self.combined_loss.encoder_loss(encoded_images, images)
			else:
				g_loss_on_encoder = self.criterion_MSE(encoded_images, images)

			# RESULT : the decoded message should be similar to the raw message
			if self.use_enhanced_loss:
				g_loss_on_decoder = self.combined_loss.decoder_loss(decoded_messages, messages)
			else:
				g_loss_on_decoder = self.criterion_MSE(decoded_messages, messages)

			# full loss
			if self.use_enhanced_loss:
				weights = self.adaptive_weights.get_weights()
				g_loss = weights['discriminator'] * g_loss_on_discriminator + \
						 weights['encoder'] * g_loss_on_encoder + \
						 weights['decoder'] * g_loss_on_decoder
			else:
				g_loss = self.discriminator_weight * g_loss_on_discriminator + self.encoder_weight * g_loss_on_encoder + \
						 self.decoder_weight * g_loss_on_decoder

			# psnr
			# psnr = kornia.losses.psnr_loss(encoded_images.detach(), images, 2)

			# ssim
			# ssim = 1 - 2 * kornia.losses.ssim(encoded_images.detach(), images, window_size=5, reduction="mean")
			psnr = kornia.metrics.psnr(encoded_images.detach(), images, 2).mean().item()

			ssim = kornia.metrics.ssim(encoded_images.detach(), images, window_size=5).mean().item()

		'''
		decoded message error rate
		'''
		error_rate = self.decoded_message_error_rate_batch(messages, decoded_messages)

		result = {
			"error_rate": error_rate,
			"psnr": psnr,
			"ssim": ssim,
			"g_loss": g_loss,
			"g_loss_on_discriminator": g_loss_on_discriminator,
			"g_loss_on_encoder": g_loss_on_encoder,
			"g_loss_on_decoder": g_loss_on_decoder,
			"d_cover_loss": d_cover_loss,
			"d_encoded_loss": d_encoded_loss
		}

		return result, (images, encoded_images, noised_images, messages, decoded_messages)

	def decoded_message_error_rate(self, message, decoded_message):
		length = message.shape[0]

		message = message.gt(0.5)
		decoded_message = decoded_message.gt(0.5)
		error_rate = float(sum(message != decoded_message)) / length
		return error_rate

	def decoded_message_error_rate_batch(self, messages, decoded_messages):
		error_rate = 0.0
		batch_size = len(messages)
		for i in range(batch_size):
			error_rate += self.decoded_message_error_rate(messages[i], decoded_messages[i])
		error_rate /= batch_size
		return error_rate

	def save_model(self, path_encoder_decoder: str, path_discriminator: str):
		torch.save(self.encoder_decoder.module.state_dict(), path_encoder_decoder)
		torch.save(self.discriminator.module.state_dict(), path_discriminator)

	def load_model(self, path_encoder_decoder: str, path_discriminator: str):
		self.load_model_ed(path_encoder_decoder)
		self.load_model_dis(path_discriminator)

	def load_model_ed(self, path_encoder_decoder: str):
		self.encoder_decoder.module.load_state_dict(torch.load(path_encoder_decoder))

	def load_model_dis(self, path_discriminator: str):
		self.discriminator.module.load_state_dict(torch.load(path_discriminator))
