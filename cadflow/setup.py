from setuptools import Extension, setup


setup(
    name="cadflow",
    version="0.1.0",
    packages=["cadflow"],
    package_dir={"cadflow": "."},
    ext_modules=[
        Extension(
            "cadflow._engine",
            sources=["engine/binding.c"],
            include_dirs=["engine"],
            extra_compile_args=["-O3", "-Wall", "-Wextra", "-Werror", "-std=c11"],
        )
    ],
)
