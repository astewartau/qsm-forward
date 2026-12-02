from setuptools import setup, find_packages

setup(
    name='qsm-forward',
    use_scm_version=True,
    setup_requires=['setuptools-scm'],
    packages=find_packages(),
    include_package_data=True,
    package_data={ 'qsm_forward': ['label.json', 'challenge_values/*.yaml'] },
    url='https://github.com/astewartau/qsm-forward',
    author='Ashley Stewart',
    description='A forward-model simulation for Quantitative Susceptibility Mapping',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    install_requires=[
        'numpy',
        'scipy',
        'nibabel',
        'nilearn',
        'dipy',
        'PyWavelets',
        'h5py',
        'PyYAML',
    ],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: GNU General Public License v3 (GPLv3)',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
    ],
    entry_points={
        'console_scripts': [
            'qsm-forward=qsm_forward.main:main',
            'qsm-forward-challenge=qsm_forward.challenge:main',
        ],
    },
)

