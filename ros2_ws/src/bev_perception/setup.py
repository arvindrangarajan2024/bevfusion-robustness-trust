import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'bev_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='BEVFusion inference node: camera + LiDAR to 3D detections.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'bevfusion_node = bev_perception.bevfusion_node:main',
        ],
    },
)
