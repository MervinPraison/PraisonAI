// Its own file, so that what is loaded with the package can name it without the lazy users of the resolver taking it out of the joined file.
export { providerFor, backendFor, type ConnectionOptions } from './backend-resolver';
