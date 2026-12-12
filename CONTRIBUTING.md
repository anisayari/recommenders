# How to Contribute

We'd love to accept your patches and contributions to this project. There are
just a few small guidelines you need to follow.

## Contributor License Agreement

Contributions to this project must be accompanied by a Contributor License
Agreement (CLA). You (or your employer) retain the copyright to your
contribution; this simply gives us permission to use and redistribute your
contributions as part of the project. Head over to
<https://cla.developers.google.com/> to see your current agreements on file or
to sign a new one.

You generally only need to submit a CLA once, so if you've already submitted one
(even if it was for a different project), you probably don't need to do it
again.

## Code reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://help.github.com/articles/about-pull-requests/) for more
information on using pull requests.

## Community Guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).
## Maintaining example notebooks

Install the docs extras for the notebook utilities. Run these commands from
the repository root on a single notebook or a directory of notebooks.

```sh
python tensorflow_recommenders/examples/nbtool.py format docs/examples
python tensorflow_recommenders/examples/nbtool.py clean docs/examples/quickstart.ipynb
```

`format` keeps existing outputs. `clean` removes code outputs, execution counts
and transient Colab metadata. Both commands validate and stage each file before
replacing the original. `check` and `check_all` execute notebook code via Jupyter
and require a Python kernel and nbconvert. Only use them on trusted notebooks.
