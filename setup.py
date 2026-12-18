from setuptools import Extension, setup


setup(
    name="seaflow",
    version="0.1.0",
    packages=["seaflow"],
    package_dir={"seaflow": "."},
    ext_modules=[
        Extension(
            "seaflow._engine",
            sources=["engine/binding.c"],
            include_dirs=["engine"],
            extra_compile_args=["-O3", "-Wall", "-Wextra", "-Werror", "-std=c11"],
        )
    ],
)
