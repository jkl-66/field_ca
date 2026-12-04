"""Pinned DiffTumor inputs (third party, CC BY-NC-ND 4.0: NOT shipped in this repo; fetched or placed by the user under
<data_root>, see docs/ASSETS.md and scripts/difftumor_fetch.py). Our metadata only: file list, sizes, Git blob sha1 of the
17 source files used by the render path at the pinned commit, sha256 and download URL of each weight file."""
REPO = 'MrGiovanni/DiffTumor'
COMMIT = 'ad45fb4e8bbec94105938e69deaca62fd6812c0c'
HF_REVISION = '089ba0f3f94a7858603a55106791d7d977d7bc0b'
SOURCE_URL = 'https://raw.githubusercontent.com/' + REPO + '/' + COMMIT + '/'
SOURCE_FILES = (
    ('CITATION.cff', 1751, '949d1a2165d5e2b2de60c599132a85e03a170978'),
    ('LICENSE', 15379, '0bf362000ce131848894f81e141089468412e1a5'),
    ('README.md', 14486, '291d379ac8ff097bb4e4283a6753167b0cc24d7f'),
    ('STEP3.SegmentationModel/TumorGeneration/diffusion_config/ddpm.yaml', 597, '3af1a9b0b10ac2322f61f072f3bd80779d117347'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/ddpm/__init__.py', 57, 'a01336e46e37471097d8e1420d0ffd5d803a1edd'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/ddpm/ddim.py', 10986, '1bc51f94355732aedb0ffd254b8166144c468370'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/ddpm/diffusion.py', 32677, '87111dc3b2ab671e798efc3a320ae81d024f20b9'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/ddpm/text.py', 1968, '42dca78bec5075fb4f59c522aa3d00cc395d7536'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/ddpm/time_embedding.py', 2529, '7c911fa4f485295005cda9c9c2099db3ddbda15c'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/ddpm/unet.py', 8248, 'e9cae8021e874a92b6baaaf4decd802516c2dc87'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/ddpm/util.py', 9628, '2047cf56802046bbf37cfd33f819ed75a239a7df'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/vq_gan_3d/model/__init__.py', 81, '38c08845c1ee2f7b4b52bf95fa282b0808931a3a'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/vq_gan_3d/model/codebook.py', 4390, 'c17ed701a2824cc0dcd75670d47a6ab3842e9d35'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/vq_gan_3d/model/lpips.py', 6666, '019434b9b29945d67e6e0a95dec324df7ff908f3'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/vq_gan_3d/model/vqgan.py', 23215, 'a64ec8878c0ecbf418775e2958b2cbf578ce2918'),
    ('STEP3.SegmentationModel/TumorGeneration/ldm/vq_gan_3d/utils.py', 4896, 'acf1a21270d98d0a1ea9935d00f9f16d89d54551'),
    ('STEP3.SegmentationModel/TumorGeneration/utils.py', 20732, 'ba57225717ea270143cd9d471838a159a3253ab5'),
)
# site key -> (sha256, download URL, how it is obtained)
WEIGHTS = {
    'difftumor_diffusion': ('185239c5a1b0c03334c09e77ec0126bef221a58c5f7685b59013d57c7f5f9a3f',
                            'https://huggingface.co/' + REPO + '/resolve/' + HF_REVISION + '/DiffusionModel/pancreas_noearly.pt',
                            'downloaded (DiffTumor pancreas diffusion model, Hugging Face, pinned revision)'),
    'difftumor_autoencoder': ('be83639891cc1f14527feadef9484b2d3887fc5f513b4026a90faa230856ffed',
                              'https://huggingface.co/' + REPO + '/resolve/main/AutoencoderModel/AutoencoderModel.ckpt',
                              'downloaded (DiffTumor autoencoder, Hugging Face; sha256 pinned)'),
    'difftumor_vgg': ('397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0',
                      'https://download.pytorch.org/models/vgg16-397923af.pth',
                      'downloaded (torchvision VGG16, used by the DiffTumor LPIPS module through torch.hub, offline cache)'),
}
