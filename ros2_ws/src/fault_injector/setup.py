from setuptools import find_packages, setup

package_name = 'fault_injector'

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
    description='Republishes camera topics with natural corruptions (fog, dark, glare, blur, drop).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'fault_injector_node = fault_injector.fault_injector_node:main',
        ],
    },
)
