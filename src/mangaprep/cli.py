import typer

app = typer.Typer(help="Clean up raw manga scans.")


@app.command()
def main(input: str = typer.Argument(..., help="Folder, image, or .cbz/.zip")):
    typer.echo(f"mangaprep: not implemented yet ({input})")
