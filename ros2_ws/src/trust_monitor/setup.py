from setuptools import find_packages, setup

package_name = 'trust_monitor'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Rule-based per-camera health and scene trust monitor.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'monitor_node = trust_monitor.monitor_node:main',
        ],
    },
)
