from glob import glob
from setuptools import setup

package_name = 'sc1877_task4a'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SC1877',
    maintainer_email='team@example.com',
    description='eYRC Strata Cobot Task 4A ore detector',
    license='MIT',
    entry_points={
        'console_scripts': [
            'ore_detector = sc1877_task4a.ore_detector:main',
            'hsv_tuner = sc1877_task4a.hsv_tuner:main',
        ],
    },
)
